//! Daneel's control-plane store. The controller owns the database connection.

use std::any::Any;
use std::collections::HashMap;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::DateTime;
use chrono::Utc;
use codex_protocol::ThreadId;
use codex_protocol::models::PermissionProfile;
use codex_protocol::protocol::AskForApproval;
use codex_protocol::protocol::ThreadHistoryMode;
use codex_rollout::RolloutItem;
use serde::Deserialize;
use serde::Serialize;

use crate::AppendThreadItemsParams;
use crate::ArchiveThreadParams;
use crate::CreateThreadParams;
use crate::DeleteThreadParams;
use crate::ListThreadsParams;
use crate::LoadThreadHistoryParams;
use crate::PersistContext;
use crate::ReadThreadByRolloutPathParams;
use crate::ReadThreadParams;
use crate::ResumeThreadParams;
use crate::SortDirection;
use crate::StoredModelContext;
use crate::StoredThread;
use crate::StoredThreadHistory;
use crate::ThreadMetadataPatch;
use crate::ThreadPage;
use crate::ThreadRelationFilter;
use crate::ThreadSortKey;
use crate::ThreadStore;
use crate::ThreadStoreError;
use crate::ThreadStoreFuture;
use crate::ThreadStoreResult;
use crate::UpdateThreadMetadataParams;
use crate::error::reject_paginated_history_mode;
use crate::in_memory::initial_session_meta;

#[derive(Debug, Serialize, Deserialize)]
struct Record {
    created: CreateThreadParams,
    items: Vec<RolloutItem>,
    metadata: ThreadMetadataPatch,
    created_at: DateTime<Utc>,
    archived_at: Option<DateTime<Utc>>,
}

impl Record {
    fn new(created: CreateThreadParams) -> Self {
        let created_at = Utc::now();
        let mut meta = initial_session_meta(&created);
        meta.meta.timestamp = created_at.to_rfc3339();
        Self {
            created,
            items: vec![RolloutItem::SessionMeta(Box::new(meta))],
            metadata: ThreadMetadataPatch::default(),
            created_at,
            archived_at: None,
        }
    }

    fn check_archived(&self, include_archived: bool) -> ThreadStoreResult<()> {
        if self.archived_at.is_some() && !include_archived {
            return Err(ThreadStoreError::ThreadNotFound {
                thread_id: self.created.thread_id,
            });
        }
        Ok(())
    }

    fn stored_thread(&self, include_history: bool) -> StoredThread {
        let created = &self.created;
        let metadata = &self.metadata;
        let created_at = metadata.created_at.unwrap_or(self.created_at);
        let updated_at = metadata.updated_at.unwrap_or(created_at);
        StoredThread {
            creator_user_id: created
                .creator_user_id
                .clone()
                .or_else(|| metadata.creator_user_id.clone()),
            creator_account_id: created
                .creator_account_id
                .clone()
                .or_else(|| metadata.creator_account_id.clone()),
            originator: Some(created.originator.clone()),
            thread_id: created.thread_id,
            extra_config: created.extra_config.clone(),
            rollout_path: None,
            forked_from_id: created.forked_from_id,
            attached_to_thread_id: created.forked_from_id.filter(|_| created.attached_thread),
            parent_thread_id: created.parent_thread_id,
            preview: metadata.preview.clone().unwrap_or_default(),
            name: metadata.name.clone().flatten(),
            model_provider: metadata
                .model_provider
                .clone()
                .unwrap_or_else(|| created.metadata.model_provider.clone()),
            model: metadata.model.clone(),
            reasoning_effort: metadata.reasoning_effort.clone().flatten(),
            created_at,
            updated_at,
            recency_at: metadata.advance_recency_at.unwrap_or(updated_at),
            archived_at: self.archived_at,
            section: None,
            section_position: None,
            section_entered_at: None,
            project_id: metadata.project_id.clone().flatten(),
            daybreak_enabled: metadata.daybreak_enabled,
            cwd: metadata
                .cwd
                .clone()
                .or_else(|| created.metadata.cwd.clone())
                .unwrap_or_default(),
            cli_version: metadata.cli_version.clone().unwrap_or_default(),
            source: metadata
                .source
                .clone()
                .unwrap_or_else(|| created.source.clone()),
            history_mode: created.history_mode,
            thread_source: metadata
                .thread_source
                .clone()
                .unwrap_or_else(|| created.thread_source.clone()),
            agent_nickname: metadata
                .agent_nickname
                .clone()
                .unwrap_or_else(|| created.source.get_nickname()),
            agent_role: metadata
                .agent_role
                .clone()
                .unwrap_or_else(|| created.source.get_agent_role()),
            agent_path: metadata.agent_path.clone().flatten(),
            git_info: crate::in_memory::git_info_from_patch(metadata),
            approval_mode: metadata.approval_mode.unwrap_or(AskForApproval::Never),
            permission_profile: metadata
                .permission_profile
                .clone()
                .unwrap_or_else(PermissionProfile::read_only),
            token_usage: metadata.token_usage.clone(),
            first_user_message: metadata.first_user_message.clone(),
            history: include_history.then(|| StoredThreadHistory {
                thread_id: created.thread_id,
                items: self.items.clone(),
                revision: None,
            }),
        }
    }
}

#[derive(Deserialize)]
struct VersionedRecord {
    revision: u64,
    data: Record,
}

#[derive(Deserialize)]
struct Acknowledgement {
    revision: u64,
}

#[derive(Serialize)]
struct SaveRequest<'a> {
    revision: Option<u64>,
    data: &'a Record,
}

#[derive(Serialize)]
struct DeleteRequest {
    revision: u64,
}

/// Uses compare-and-swap writes over the guest's dedicated controller connection.
/// Acquiring a writer advances the revision, fencing a process left behind by a guest restart.
/// Each append commits synchronously. An ambiguous response is surfaced without retrying a write.
pub struct DaneelThreadStore {
    endpoint: String,
    token_file: PathBuf,
    client: Result<reqwest::Client, reqwest::Error>,
    writers: tokio::sync::Mutex<HashMap<ThreadId, Writer>>,
    model_ids: Arc<codex_state::MemoryModelIdStore>,
}

struct Writer {
    revision: u64,
    history_mode: ThreadHistoryMode,
    fault: Option<ThreadStoreError>,
}

impl Writer {
    fn new(revision: u64, history_mode: ThreadHistoryMode) -> Self {
        Self {
            revision,
            history_mode,
            fault: None,
        }
    }

    fn result<T>(&mut self, result: ThreadStoreResult<T>) -> ThreadStoreResult<T> {
        if let Err(error) = &result {
            self.fault.get_or_insert_with(|| error.clone());
        }
        result
    }

    fn check(&self) -> ThreadStoreResult<()> {
        self.fault.clone().map_or(Ok(()), Err)
    }
}

impl DaneelThreadStore {
    pub fn new(endpoint: String, token_file: PathBuf) -> Self {
        Self {
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            token_file,
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(30))
                .build(),
            writers: tokio::sync::Mutex::default(),
            model_ids: Arc::new(codex_state::MemoryModelIdStore::default()),
        }
    }

    async fn request(
        &self,
        method: reqwest::Method,
        thread_id: Option<ThreadId>,
    ) -> ThreadStoreResult<reqwest::RequestBuilder> {
        let secret = tokio::fs::read_to_string(&self.token_file)
            .await
            .map_err(|error| internal(format!("could not read the Daneel store token: {error}")))?;
        let token = secret.trim();
        if token.is_empty() {
            return Err(internal("the Daneel store token is empty"));
        }
        let url = match thread_id {
            Some(thread_id) => format!("{}/v1/threads/{thread_id}", self.endpoint),
            None => format!("{}/v1/threads", self.endpoint),
        };
        let client = self
            .client
            .as_ref()
            .map_err(|error| internal(error.to_string()))?;
        Ok(client.request(method, url).bearer_auth(token))
    }

    async fn send(
        request: reqwest::RequestBuilder,
        thread_id: Option<ThreadId>,
        write: bool,
    ) -> ThreadStoreResult<reqwest::Response> {
        let response = request
            .send()
            .await
            .map_err(|error| transport_error(error, write))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        match (status, thread_id) {
            (reqwest::StatusCode::NOT_FOUND, Some(thread_id)) => {
                Err(ThreadStoreError::ThreadNotFound { thread_id })
            }
            (reqwest::StatusCode::CONFLICT, Some(thread_id)) => Err(writer_conflict(thread_id)),
            (_, _) if write && status.is_server_error() => Err(ThreadStoreError::OutcomeUnknown {
                message: format!("Daneel store returned {status}"),
            }),
            (_, _) => Err(internal(format!("Daneel store returned {status}"))),
        }
    }

    async fn read(&self, thread_id: ThreadId) -> ThreadStoreResult<VersionedRecord> {
        let request = self.request(reqwest::Method::GET, Some(thread_id)).await?;
        let row: VersionedRecord = Self::send(request, Some(thread_id), false)
            .await?
            .json()
            .await
            .map_err(|error| transport_error(error, false))?;
        if row.data.created.thread_id != thread_id {
            return Err(internal(
                "Daneel store returned a record for the wrong thread",
            ));
        }
        Ok(row)
    }

    async fn save(&self, revision: Option<u64>, data: &Record) -> ThreadStoreResult<u64> {
        let thread_id = data.created.thread_id;
        let request = self.request(reqwest::Method::PUT, Some(thread_id)).await?;
        let ack: Acknowledgement = Self::send(
            request.json(&SaveRequest { revision, data }),
            Some(thread_id),
            true,
        )
        .await?
        .json()
        .await
        .map_err(|error| transport_error(error, true))?;
        Ok(ack.revision)
    }

    async fn read_owned(
        &self,
        writer: &Writer,
        thread_id: ThreadId,
    ) -> ThreadStoreResult<VersionedRecord> {
        writer.check()?;
        let row = self.read(thread_id).await?;
        if row.revision != writer.revision {
            return Err(writer_conflict(thread_id));
        }
        Ok(row)
    }

    async fn update(
        &self,
        thread_id: ThreadId,
        include_archived: bool,
        change: impl FnOnce(&mut Record),
    ) -> ThreadStoreResult<StoredThread> {
        let mut writers = self.writers.lock().await;
        let mut writer = writers.get_mut(&thread_id);
        let result = async {
            let mut row = if let Some(writer) = writer.as_ref() {
                self.read_owned(writer, thread_id).await?
            } else {
                self.read(thread_id).await?
            };
            row.data.check_archived(include_archived)?;
            change(&mut row.data);
            let revision = self.save(Some(row.revision), &row.data).await?;
            Ok((revision, row.data.stored_thread(false)))
        }
        .await;
        if let Some(writer) = writer.take() {
            let (revision, thread) = writer.result(result)?;
            writer.revision = revision;
            Ok(thread)
        } else {
            result.map(|(_, thread)| thread)
        }
    }
}

impl ThreadStore for DaneelThreadStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn model_ids(&self) -> ThreadStoreResult<Arc<dyn codex_state::SessionModelIdStore>> {
        Ok(self.model_ids.clone())
    }

    fn create_thread(&self, params: CreateThreadParams) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            reject_paginated_history_mode(params.history_mode)?;
            let id = params.thread_id;
            let mut writers = self.writers.lock().await;
            let history_mode = params.history_mode;
            let revision = self.save(None, &Record::new(params)).await?;
            writers.insert(id, Writer::new(revision, history_mode));
            Ok(())
        })
    }

    fn resume_thread(
        &self,
        params: ResumeThreadParams,
    ) -> ThreadStoreFuture<'_, Arc<Vec<RolloutItem>>> {
        Box::pin(async move {
            let id = params.thread_id;
            if params.rollout_path.is_some() {
                return Err(unsupported("resume_by_rollout_path"));
            }
            let mut writers = self.writers.lock().await;
            if writers.contains_key(&id) {
                return Err(writer_conflict(id));
            }
            let mut row = self.read(id).await?;
            row.data.check_archived(params.include_archived)?;
            if let Some(history) = params.history
                && !matches!(history.first(), Some(RolloutItem::SessionMeta(meta)) if meta.meta.id == id)
            {
                let header = row
                    .data
                    .items
                    .first()
                    .cloned()
                    .ok_or_else(|| internal("Daneel store history has no session metadata"))?;
                row.data.items = std::iter::once(header)
                    .chain(Arc::unwrap_or_clone(history))
                    .collect();
            }
            row.data.metadata.model_provider = Some(params.metadata.model_provider);
            if params.metadata.cwd.is_some() {
                row.data.metadata.cwd = params.metadata.cwd;
            }
            let revision = self.save(Some(row.revision), &row.data).await?;
            writers.insert(id, Writer::new(revision, row.data.created.history_mode));
            Ok(Arc::new(row.data.items))
        })
    }

    fn append_items(&self, params: AppendThreadItemsParams) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            let id = params.thread_id;
            let mut writers = self.writers.lock().await;
            let writer = writers.get_mut(&id).ok_or_else(|| writer_conflict(id))?;
            // Codex awaits each append before publishing the event to the client.
            // Filter transient deltas before fetching the entire remote thread.
            let mut items =
                codex_rollout::into_persisted_rollout_items(params.items, writer.history_mode);
            if items.is_empty() {
                return writer.check();
            }
            let result = async {
                let mut row = self.read_owned(writer, id).await?;
                if items
                    .iter()
                    .any(|item| matches!(item, RolloutItem::Compacted(_)))
                {
                    codex_rollout::stamp_item_ordinals(
                        codex_rollout::next_model_id_ordinals(&row.data.items).0,
                        &mut items,
                    );
                }
                row.data.items.extend(items);
                self.save(Some(row.revision), &row.data).await
            }
            .await;
            writer.revision = writer.result(result)?;
            Ok(())
        })
    }

    fn persist_thread(
        &self,
        thread_id: ThreadId,
        _context: PersistContext,
    ) -> ThreadStoreFuture<'_, ()> {
        self.flush_thread(thread_id)
    }

    fn flush_thread(&self, thread_id: ThreadId) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            let mut writers = self.writers.lock().await;
            let writer = writers
                .get_mut(&thread_id)
                .ok_or_else(|| writer_conflict(thread_id))?;
            let result = self.read_owned(writer, thread_id).await;
            writer.result(result)?;
            Ok(())
        })
    }

    fn shutdown_thread(&self, thread_id: ThreadId) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            self.writers
                .lock()
                .await
                .remove(&thread_id)
                .map_or(Ok(()), |writer| writer.check())
        })
    }

    fn discard_thread(&self, thread_id: ThreadId) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            self.writers.lock().await.remove(&thread_id);
            Ok(())
        })
    }

    fn load_history(
        &self,
        params: LoadThreadHistoryParams,
    ) -> ThreadStoreFuture<'_, StoredThreadHistory> {
        Box::pin(async move {
            let id = params.thread_id;
            let row = self.read(id).await?;
            row.data.check_archived(params.include_archived)?;
            Ok(StoredThreadHistory {
                thread_id: id,
                items: row.data.items,
                revision: None,
            })
        })
    }

    fn load_latest_model_context(
        &self,
        params: LoadThreadHistoryParams,
    ) -> ThreadStoreFuture<'_, StoredModelContext> {
        Box::pin(async move {
            let history = self.load_history(params).await?;
            Ok(StoredModelContext {
                thread_id: history.thread_id,
                items: history.items,
                revision: None,
            })
        })
    }

    fn read_thread(&self, params: ReadThreadParams) -> ThreadStoreFuture<'_, StoredThread> {
        Box::pin(async move {
            let writers = self.writers.lock().await;
            let row = if let Some(writer) = writers.get(&params.thread_id) {
                self.read_owned(writer, params.thread_id).await?
            } else {
                self.read(params.thread_id).await?
            };
            row.data.check_archived(params.include_archived)?;
            Ok(row.data.stored_thread(params.include_history))
        })
    }

    fn read_thread_by_rollout_path(
        &self,
        _params: ReadThreadByRolloutPathParams,
    ) -> ThreadStoreFuture<'_, StoredThread> {
        Box::pin(async { Err(unsupported("read_thread_by_rollout_path")) })
    }

    fn list_threads(&self, params: ListThreadsParams) -> ThreadStoreFuture<'_, ThreadPage> {
        Box::pin(async move {
            let request = self.request(reqwest::Method::GET, None).await?;
            let rows: Vec<VersionedRecord> = Self::send(request, None, false)
                .await?
                .json()
                .await
                .map_err(|error| transport_error(error, false))?;
            list_records(rows, params)
        })
    }

    fn update_thread_metadata(
        &self,
        params: UpdateThreadMetadataParams,
    ) -> ThreadStoreFuture<'_, Option<StoredThread>> {
        Box::pin(async move {
            self.update(params.thread_id, params.include_archived, |record| {
                record.metadata.merge(params.patch);
            })
            .await
            .map(Some)
        })
    }

    fn archive_thread(&self, params: ArchiveThreadParams) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            self.update(params.thread_id, true, |record| {
                record.archived_at.get_or_insert_with(Utc::now);
            })
            .await
            .map(|_| ())
        })
    }

    fn unarchive_thread(&self, params: ArchiveThreadParams) -> ThreadStoreFuture<'_, StoredThread> {
        Box::pin(async move {
            self.update(params.thread_id, true, |record| record.archived_at = None)
                .await
        })
    }

    fn delete_thread(&self, params: DeleteThreadParams) -> ThreadStoreFuture<'_, ()> {
        Box::pin(async move {
            let id = params.thread_id;
            let writers = self.writers.lock().await;
            if writers.contains_key(&id) {
                return Err(writer_conflict(id));
            }
            let row = self.read(id).await?;
            let request = self.request(reqwest::Method::DELETE, Some(id)).await?;
            Self::send(
                request.json(&DeleteRequest {
                    revision: row.revision,
                }),
                Some(id),
                true,
            )
            .await?;
            Ok(())
        })
    }
}

fn list_records(
    rows: Vec<VersionedRecord>,
    params: ListThreadsParams,
) -> ThreadStoreResult<ThreadPage> {
    let mut items: Vec<_> = rows
        .into_iter()
        .map(|row| row.data.stored_thread(false))
        .collect();
    let mut descendants = HashSet::new();
    if let Some(ThreadRelationFilter::DescendantsOf(ancestor)) = params.relation_filter {
        descendants.insert(ancestor);
        loop {
            let count = descendants.len();
            for item in &items {
                if item
                    .parent_thread_id
                    .is_some_and(|parent| descendants.contains(&parent))
                {
                    descendants.insert(item.thread_id);
                }
            }
            if descendants.len() == count {
                break;
            }
        }
        descendants.remove(&ancestor);
    }
    items.retain(|item| {
        let matches_relation = match params.relation_filter {
            Some(ThreadRelationFilter::IncludeAttached) => true,
            Some(ThreadRelationFilter::AttachedThreadsOf(id)) => {
                item.attached_to_thread_id == Some(id)
            }
            Some(ThreadRelationFilter::DirectChildrenOf(id)) => item.parent_thread_id == Some(id),
            Some(ThreadRelationFilter::DescendantsOf(_)) => descendants.contains(&item.thread_id),
            None => item.attached_to_thread_id.is_none(),
        };
        matches_relation
            && item.archived_at.is_some() == params.archived
            && params
                .included_thread_ids
                .as_ref()
                .is_none_or(|ids| ids.contains(&item.thread_id))
            && (params.allowed_sources.is_empty() || params.allowed_sources.contains(&item.source))
            && params.model_providers.as_ref().is_none_or(|providers| {
                providers.is_empty() || providers.contains(&item.model_provider)
            })
            && params
                .cwd_filters
                .as_ref()
                .is_none_or(|paths| paths.contains(&item.cwd))
            && params.section.as_ref().is_none_or(Option::is_none)
            && params
                .project_id
                .as_ref()
                .is_none_or(|project| *project == item.project_id)
            && params.search_term.as_ref().is_none_or(|term| {
                item.name.as_deref().is_some_and(|name| name.contains(term))
                    || item.preview.contains(term)
            })
    });
    let time_key = |item: &StoredThread| match params.sort_key {
        ThreadSortKey::CreatedAt | ThreadSortKey::SectionPosition => item.created_at,
        ThreadSortKey::UpdatedAt => item.updated_at,
        ThreadSortKey::RecencyAt => item.recency_at,
    };
    items.sort_by_cached_key(|item| (time_key(item), item.thread_id.to_string()));
    if params.sort_direction == SortDirection::Desc {
        items.reverse();
    }
    if let Some(cursor) = &params.cursor {
        let position = items
            .iter()
            .position(|item| item.thread_id.to_string() == *cursor)
            .ok_or_else(|| ThreadStoreError::InvalidRequest {
                message: "invalid Daneel thread-list cursor".to_owned(),
            })?;
        items.drain(..=position);
    }
    let next_cursor = if items.len() > params.page_size && params.page_size > 0 {
        items
            .get(params.page_size - 1)
            .map(|item| item.thread_id.to_string())
    } else {
        None
    };
    items.truncate(params.page_size);
    Ok(ThreadPage { items, next_cursor })
}

fn writer_conflict(thread_id: ThreadId) -> ThreadStoreError {
    ThreadStoreError::Conflict {
        message: format!("Daneel writer for thread {thread_id} is stale or already open"),
    }
}

fn transport_error(error: reqwest::Error, write: bool) -> ThreadStoreError {
    let message = error.without_url().to_string();
    if write {
        ThreadStoreError::OutcomeUnknown { message }
    } else {
        internal(message)
    }
}

fn unsupported(operation: &'static str) -> ThreadStoreError {
    ThreadStoreError::Unsupported { operation }
}

fn internal(message: impl Into<String>) -> ThreadStoreError {
    ThreadStoreError::Internal {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use codex_protocol::protocol::AgentMessageContentDeltaEvent;
    use codex_protocol::protocol::AgentMessageEvent;
    use codex_protocol::protocol::EventMsg;

    #[tokio::test]
    async fn streaming_deltas_need_no_store_access_but_durable_messages_still_do() {
        // No token file exists. Any attempt to read or write remote history must fail.
        let dir = tempfile::tempdir().unwrap();
        let store = DaneelThreadStore::new(String::new(), dir.path().join("missing-token"));
        let thread_id = ThreadId::new();
        let delta = RolloutItem::EventMsg {
            event: EventMsg::AgentMessageContentDelta(AgentMessageContentDeltaEvent {
                thread_id: thread_id.to_string(),
                turn_id: "turn".into(),
                item_id: "item".into(),
                delta: "hello".into(),
            }),
            metadata: None,
        };
        let append = |items| store.append_items(AppendThreadItemsParams { thread_id, items });
        assert!(matches!(
            append(vec![delta.clone()]).await,
            Err(ThreadStoreError::Conflict { .. })
        ));
        store
            .writers
            .lock()
            .await
            .insert(thread_id, Writer::new(1, ThreadHistoryMode::Legacy));
        append(vec![delta.clone()]).await.unwrap();

        let completed = RolloutItem::EventMsg {
            event: EventMsg::AgentMessage(AgentMessageEvent {
                message: "hello".into(),
                moderation: None,
                phase: None,
                memory_citation: None,
                delivery: None,
                questions: None,
            }),
            metadata: None,
        };
        let error = append(vec![delta.clone(), completed]).await.unwrap_err();
        assert!(matches!(error, ThreadStoreError::Internal { .. }));
        // A transient append must still surface an earlier writer failure.
        std::fs::write(dir.path().join("missing-token"), "test-only").unwrap();
        assert_eq!(
            append(vec![delta]).await.unwrap_err().to_string(),
            error.to_string()
        );
    }
}
