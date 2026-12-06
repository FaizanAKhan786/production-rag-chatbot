// RAG Chatbot - Multi-Turn & Document-Aware Frontend Application
// No framework, no dependencies

const API_URL = '/chat';
const SESSIONS_URL = '/sessions';
const DOCUMENTS_URL = '/documents';
const MAX_QUERY_LENGTH = 1000;
const STORAGE_KEY = 'rag_active_session_id';

// DOM elements
const chatArea = document.getElementById('chatArea');
const queryInput = document.getElementById('queryInput');
const sendBtn = document.getElementById('sendBtn');
const stopBtn = document.getElementById('stopBtn');
const statusEl = document.getElementById('status');
const sessionSelect = document.getElementById('sessionSelect');
const newChatBtn = document.getElementById('newChatBtn');
const deleteChatBtn = document.getElementById('deleteChatBtn');

// Knowledge base drawer elements
const docsToggleBtn = document.getElementById('docsToggleBtn');
const docsDrawer = document.getElementById('docsDrawer');
const docsCloseBtn = document.getElementById('docsCloseBtn');
const uploadZone = document.getElementById('uploadZone');
const docUploadInput = document.getElementById('docUploadInput');
const uploadStatus = document.getElementById('uploadStatus');
const docsList = document.getElementById('docsList');
const filterSummary = document.getElementById('filterSummary');
const clearFilterBtn = document.getElementById('clearFilterBtn');

let isStreaming = false;
let activeAbortController = null;
let currentSessionId = localStorage.getItem(STORAGE_KEY) || null;
const selectedSources = new Set();

// --- Safe Markdown & Inline Citation Rendering ---

function escapeHtml(str) {
    return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatInlineMarkdown(escapedLine) {
    // Inline code first so formatting inside backticks is untouched
    const codeTokens = [];
    let out = escapedLine.replace(/`([^`]+)`/g, (_, code) => {
        const idx = codeTokens.length;
        codeTokens.push(`<code>${code}</code>`);
        return `\u0000CODE${idx}\u0000`;
    });

    out = out
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/\*([^*]+)\*/g, '<em>$1</em>')
        .replace(/\[(\d+)\]/g, '<button type="button" class="inline-cite-btn" data-cite="$1">[$1]</button>');

    return out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeTokens[Number(idx)]);
}

function renderMarkdownSafe(rawText) {
    if (!rawText) return '';
    const escaped = escapeHtml(rawText);

    // Extract fenced code blocks safely
    const blocks = [];
    const withPlaceholders = escaped.replace(/```[^\n]*\n([\s\S]*?)```/g, (_, code) => {
        const idx = blocks.length;
        blocks.push(`<pre><code>${code.replace(/\n$/, '')}</code></pre>`);
        return `\n\u0000BLOCK${idx}\u0000\n`;
    });

    const lines = withPlaceholders.split('\n');
    const htmlParts = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
        if (inUl) { htmlParts.push('</ul>'); inUl = false; }
        if (inOl) { htmlParts.push('</ol>'); inOl = false; }
    };

    for (const line of lines) {
        const trimmed = line.trim();
        const blockMatch = trimmed.match(/^\u0000BLOCK(\d+)\u0000$/);
        if (blockMatch) {
            closeLists();
            htmlParts.push(blocks[Number(blockMatch[1])]);
            continue;
        }
        if (!trimmed) {
            closeLists();
            continue;
        }
        if (trimmed.startsWith('### ')) {
            closeLists();
            htmlParts.push(`<h3>${formatInlineMarkdown(trimmed.slice(4))}</h3>`);
        } else if (trimmed.startsWith('## ')) {
            closeLists();
            htmlParts.push(`<h2>${formatInlineMarkdown(trimmed.slice(3))}</h2>`);
        } else if (trimmed.startsWith('# ')) {
            closeLists();
            htmlParts.push(`<h1>${formatInlineMarkdown(trimmed.slice(2))}</h1>`);
        } else if (trimmed.startsWith('&gt; ')) {
            closeLists();
            htmlParts.push(`<blockquote>${formatInlineMarkdown(trimmed.slice(5))}</blockquote>`);
        } else if (/^[-*]\s+/.test(trimmed)) {
            if (inOl) { htmlParts.push('</ol>'); inOl = false; }
            if (!inUl) { htmlParts.push('<ul>'); inUl = true; }
            htmlParts.push(`<li>${formatInlineMarkdown(trimmed.replace(/^[-*]\s+/, ''))}</li>`);
        } else if (/^\d+\.\s+/.test(trimmed)) {
            if (inUl) { htmlParts.push('</ul>'); inUl = false; }
            if (!inOl) { htmlParts.push('<ol>'); inOl = true; }
            htmlParts.push(`<li>${formatInlineMarkdown(trimmed.replace(/^\d+\.\s+/, ''))}</li>`);
        } else {
            closeLists();
            htmlParts.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
        }
    }
    closeLists();
    return htmlParts.join('');
}

function setFormattedAnswer(msgEl, rawText) {
    const textEl = msgEl.querySelector('.message-text');
    msgEl._rawText = rawText;
    textEl.innerHTML = renderMarkdownSafe(rawText);
    scrollToBottom();
}

// --- Message rendering ---

function createWelcomeElement() {
    const welcome = document.createElement('div');
    welcome.className = 'welcome-message';
    welcome.innerHTML = `
        <h2>Welcome!</h2>
        <p>Ask multi-turn questions about the indexed research papers. Upload PDF/Markdown files via <strong>📄 Docs</strong> or scope queries to specific sources.</p>
    `;
    return welcome;
}

function createMessageElement(role, content = '') {
    const msg = document.createElement('div');
    msg.className = `message message-${role}`;
    
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    
    if (role === 'assistant') {
        msg._rawText = content;

        const rewriteEl = document.createElement('div');
        rewriteEl.className = 'rewrite-badge';
        rewriteEl.style.display = 'none';
        bubble.appendChild(rewriteEl);

        const textEl = document.createElement('div');
        textEl.className = 'message-text';
        textEl.innerHTML = content ? renderMarkdownSafe(content) : '';
        bubble.appendChild(textEl);

        // Delegate inline citation badge clicks to expand and highlight matching source card
        textEl.addEventListener('click', (e) => {
            const btn = e.target.closest('.inline-cite-btn');
            if (!btn) return;
            const citeNum = btn.getAttribute('data-cite');
            const container = msg.querySelector('.citations-container');
            if (!container) return;
            const list = container.querySelector('.citations-list');
            const toggle = container.querySelector('.citations-toggle');
            if (list && !list.classList.contains('expanded')) {
                list.classList.add('expanded');
                if (toggle) toggle.classList.add('expanded');
            }
            const cards = container.querySelectorAll('.citation-card');
            cards.forEach((c) => c.classList.remove('highlighted'));
            const target = container.querySelector(`.citation-card[data-cite="${citeNum}"]`);
            if (target) {
                target.classList.add('highlighted');
                target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
        });
        
        const citationsEl = document.createElement('div');
        citationsEl.className = 'citations-container';
        citationsEl.style.display = 'none';
        bubble.appendChild(citationsEl);

        const timingsEl = document.createElement('div');
        timingsEl.className = 'timings-bar';
        timingsEl.style.display = 'none';
        bubble.appendChild(timingsEl);
    } else {
        bubble.textContent = content;
    }
    
    msg.appendChild(bubble);
    return msg;
}

function addUserMessage(text) {
    const welcome = chatArea.querySelector('.welcome-message');
    if (welcome) welcome.remove();
    
    const msg = createMessageElement('user', text);
    chatArea.appendChild(msg);
    scrollToBottom();
}

function addAssistantMessage(showLoading = true) {
    const msg = createMessageElement('assistant');
    chatArea.appendChild(msg);
    
    if (showLoading) {
        const textEl = msg.querySelector('.message-text');
        textEl.innerHTML = '<span class="loading-dots"><span>.</span><span>.</span><span>.</span></span>';
    }
    
    scrollToBottom();
    return msg;
}

function showRewrittenQuery(msgEl, rewrittenQuery) {
    if (!rewrittenQuery) return;
    const badge = msgEl.querySelector('.rewrite-badge');
    if (!badge) return;
    badge.textContent = `🔍 Searched: "${rewrittenQuery}"`;
    badge.style.display = 'inline-block';
}

function appendToken(msgEl, token) {
    const nextText = (msgEl._rawText || '') + token;
    setFormattedAnswer(msgEl, nextText);
}

function renderCitations(msgEl, citations) {
    if (!citations || citations.length === 0) return;
    
    const container = msgEl.querySelector('.citations-container');
    container.innerHTML = '';
    container.style.display = 'block';
    
    const header = document.createElement('button');
    header.className = 'citations-toggle';
    header.textContent = `📎 ${citations.length} source${citations.length > 1 ? 's' : ''} cited`;
    header.onclick = () => {
        const list = container.querySelector('.citations-list');
        list.classList.toggle('expanded');
        header.classList.toggle('expanded');
    };
    container.appendChild(header);
    
    const list = document.createElement('div');
    list.className = 'citations-list';
    
    for (const cite of citations) {
        const card = document.createElement('div');
        card.className = 'citation-card';
        card.setAttribute('data-cite', String(cite.citation_number));
        
        const title = document.createElement('div');
        title.className = 'citation-title';
        title.textContent = `[${cite.citation_number}] ${cite.source_file}`;
        if (cite.page && cite.page > 0) {
            title.textContent += ` · p.${cite.page}`;
        }
        card.appendChild(title);
        
        if (cite.section) {
            const section = document.createElement('div');
            section.className = 'citation-section';
            section.textContent = cite.section;
            card.appendChild(section);
        }
        
        const preview = document.createElement('div');
        preview.className = 'citation-preview';
        preview.textContent = cite.text_preview;
        card.appendChild(preview);
        
        const score = document.createElement('div');
        score.className = 'citation-score';
        score.textContent = `Relevance: ${(cite.score * 100).toFixed(1)}%`;
        card.appendChild(score);
        
        list.appendChild(card);
    }
    
    container.appendChild(list);
}

function renderTimings(msgEl, timings) {
    if (!timings) return;
    const bar = msgEl.querySelector('.timings-bar');
    if (!bar) return;
    const parts = [];
    if (typeof timings.rewrite_ms === 'number' && timings.rewrite_ms > 0) {
        parts.push(`rewrite ${timings.rewrite_ms}ms`);
    }
    if (typeof timings.retrieval_ms === 'number') {
        parts.push(`retrieval ${timings.retrieval_ms}ms`);
    }
    if (typeof timings.rerank_ms === 'number') {
        parts.push(`rerank ${timings.rerank_ms}ms`);
    }
    if (typeof timings.llm_total_ms === 'number') {
        parts.push(`llm ${timings.llm_total_ms}ms`);
    }
    if (parts.length > 0) {
        bar.textContent = `⏱️ ${parts.join(' · ')}`;
        bar.style.display = 'block';
    }
}

function showError(msgEl, errorMsg) {
    const textEl = msgEl.querySelector('.message-text');
    textEl.textContent = '';
    textEl.className = 'message-text error';
    textEl.textContent = errorMsg;
}

function scrollToBottom() {
    chatArea.scrollTop = chatArea.scrollHeight;
}

// --- Knowledge Base / Documents Management ---

function updateFilterSummary() {
    if (selectedSources.size === 0) {
        filterSummary.textContent = 'Searching all documents';
        clearFilterBtn.style.display = 'none';
    } else {
        filterSummary.textContent = `Filtering: ${selectedSources.size} doc${selectedSources.size > 1 ? 's' : ''}`;
        clearFilterBtn.style.display = 'inline';
    }
}

async function refreshDocuments() {
    try {
        const res = await fetch(DOCUMENTS_URL);
        if (!res.ok) return;
        const data = await res.json();
        const docs = data.documents || [];
        docsToggleBtn.textContent = `📄 Docs (${docs.length})`;

        const availableNames = new Set(docs.map((d) => d.source_file));
        for (const s of Array.from(selectedSources)) {
            if (!availableNames.has(s)) selectedSources.delete(s);
        }
        updateFilterSummary();

        docsList.innerHTML = '';
        if (docs.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'docs-empty';
            empty.textContent = 'No documents indexed yet. Upload a PDF, MD, or TXT file above.';
            docsList.appendChild(empty);
            return;
        }

        for (const doc of docs) {
            const item = document.createElement('div');
            item.className = 'doc-item';

            const label = document.createElement('label');
            label.className = 'doc-item-main';

            const cb = document.createElement('input');
            cb.type = 'checkbox';
            cb.checked = selectedSources.has(doc.source_file);
            cb.onchange = () => {
                if (cb.checked) selectedSources.add(doc.source_file);
                else selectedSources.delete(doc.source_file);
                updateFilterSummary();
            };

            const info = document.createElement('div');
            info.className = 'doc-item-info';

            const nameEl = document.createElement('span');
            nameEl.className = 'doc-item-name';
            nameEl.textContent = doc.source_file;

            const metaEl = document.createElement('span');
            metaEl.className = 'doc-item-meta';
            metaEl.textContent = `${doc.chunk_count} chunk${doc.chunk_count === 1 ? '' : 's'}`;

            info.appendChild(nameEl);
            info.appendChild(metaEl);
            label.appendChild(cb);
            label.appendChild(info);

            const delBtn = document.createElement('button');
            delBtn.className = 'doc-delete-btn';
            delBtn.title = `Delete ${doc.source_file}`;
            delBtn.textContent = '🗑';
            delBtn.onclick = () => deleteDocumentByHash(doc.file_hash, doc.source_file);

            item.appendChild(label);
            item.appendChild(delBtn);
            docsList.appendChild(item);
        }
    } catch (e) {
        console.error('Failed to load documents:', e);
    }
}

async function uploadDocumentFile(file) {
    if (!file) return;
    uploadStatus.textContent = `Indexing ${file.name}...`;
    const formData = new FormData();
    formData.append('file', file);

    try {
        const res = await fetch(`${DOCUMENTS_URL}/upload`, {
            method: 'POST',
            body: formData,
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            throw new Error(data.detail || `Upload failed (${res.status})`);
        }
        uploadStatus.textContent =
            data.status === 'already_indexed'
                ? `${data.file_name} already indexed.`
                : `Indexed ${data.chunks_added} chunks from ${data.file_name}.`;
        await refreshDocuments();
    } catch (err) {
        uploadStatus.textContent = `Error: ${err.message}`;
    } finally {
        docUploadInput.value = '';
    }
}

async function deleteDocumentByHash(fileHash, fileName) {
    if (!confirm(`Remove "${fileName}" from the search index?`)) return;
    uploadStatus.textContent = `Removing ${fileName}...`;
    try {
        const res = await fetch(`${DOCUMENTS_URL}/${encodeURIComponent(fileHash)}`, {
            method: 'DELETE',
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.detail || `Delete failed (${res.status})`);
        }
        uploadStatus.textContent = `Removed ${fileName}.`;
        await refreshDocuments();
    } catch (err) {
        uploadStatus.textContent = `Error: ${err.message}`;
    }
}

// --- Session Management ---

function setActiveSession(sessionId) {
    currentSessionId = sessionId || null;
    if (currentSessionId) {
        localStorage.setItem(STORAGE_KEY, currentSessionId);
        deleteChatBtn.style.display = 'inline-block';
    } else {
        localStorage.removeItem(STORAGE_KEY);
        deleteChatBtn.style.display = 'none';
    }
}

async function refreshSessions() {
    try {
        const res = await fetch(SESSIONS_URL);
        if (!res.ok) return;
        const data = await res.json();
        const sessions = data.sessions || [];

        sessionSelect.innerHTML = '';
        const newOpt = document.createElement('option');
        newOpt.value = '';
        newOpt.textContent = '+ New Conversation';
        sessionSelect.appendChild(newOpt);

        for (const s of sessions) {
            const opt = document.createElement('option');
            opt.value = s.session_id;
            const turns = Math.floor((s.message_count || 0) / 2);
            opt.textContent = `${s.title} (${turns}t)`;
            sessionSelect.appendChild(opt);
        }

        if (currentSessionId) {
            sessionSelect.value = currentSessionId;
        }
    } catch (e) {
        console.error('Failed to load sessions:', e);
    }
}

async function loadSession(sessionId) {
    if (!sessionId) {
        startNewChat();
        return;
    }

    try {
        const res = await fetch(`${SESSIONS_URL}/${encodeURIComponent(sessionId)}`);
        if (!res.ok) {
            setActiveSession(null);
            await refreshSessions();
            return;
        }
        const session = await res.json();
        setActiveSession(session.session_id);
        chatArea.innerHTML = '';

        const messages = session.messages || [];
        if (messages.length === 0) {
            chatArea.appendChild(createWelcomeElement());
            return;
        }

        let pendingRewrite = null;
        for (const msg of messages) {
            if (msg.role === 'user') {
                addUserMessage(msg.content);
                pendingRewrite = msg.rewritten_query || null;
            } else if (msg.role === 'assistant') {
                const msgEl = addAssistantMessage(false);
                if (pendingRewrite) {
                    showRewrittenQuery(msgEl, pendingRewrite);
                    pendingRewrite = null;
                }
                setFormattedAnswer(msgEl, msg.content);
                renderCitations(msgEl, msg.citations || []);
            }
        }
        scrollToBottom();
    } catch (e) {
        console.error('Failed to load session:', e);
    }
}

function startNewChat() {
    setActiveSession(null);
    sessionSelect.value = '';
    chatArea.innerHTML = '';
    chatArea.appendChild(createWelcomeElement());
    queryInput.focus();
}

async function deleteCurrentSession() {
    if (!currentSessionId || isStreaming) return;
    try {
        await fetch(`${SESSIONS_URL}/${encodeURIComponent(currentSessionId)}`, {
            method: 'DELETE',
        });
    } catch (e) {
        console.error('Failed to delete session:', e);
    }
    startNewChat();
    await refreshSessions();
}

// --- SSE Streaming ---

function handleSseEvent(assistantMsg, eventType, data) {
    if (eventType === 'meta') {
        try {
            const meta = JSON.parse(data);
            if (meta.session_id) {
                setActiveSession(meta.session_id);
            }
            if (meta.was_rewritten && meta.rewritten_query) {
                showRewrittenQuery(assistantMsg, meta.rewritten_query);
            }
        } catch (e) {
            console.error('Failed to parse meta event:', e);
        }
    } else if (eventType === 'token') {
        appendToken(assistantMsg, data);
    } else if (eventType === 'done') {
        try {
            const doneData = JSON.parse(data);
            if (doneData.session_id) {
                setActiveSession(doneData.session_id);
            }
            renderCitations(assistantMsg, doneData.citations);
            renderTimings(assistantMsg, doneData.timings);

            if (doneData.no_context) {
                assistantMsg.querySelector('.bubble').classList.add('no-context');
            }
        } catch (e) {
            console.error('Failed to parse done event:', e);
        }
    } else if (eventType === 'error') {
        try {
            const errData = JSON.parse(data);
            showError(assistantMsg, errData.detail || errData.error);
        } catch (e) {
            showError(assistantMsg, data);
        }
    }
}

async function sendQuery(query) {
    if (isStreaming) return;
    if (!query.trim()) return;
    if (query.length > MAX_QUERY_LENGTH) {
        alert(`Query too long. Maximum ${MAX_QUERY_LENGTH} characters.`);
        return;
    }
    
    isStreaming = true;
    activeAbortController = new AbortController();
    setStatus('Thinking...');
    sendBtn.disabled = true;
    stopBtn.style.display = 'flex';
    queryInput.disabled = true;
    
    addUserMessage(query);
    const assistantMsg = addAssistantMessage();
    
    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: activeAbortController.signal,
            body: JSON.stringify({
                query: query,
                session_id: currentSessionId,
                source_filter: Array.from(selectedSources),
            }),
        });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `Server error: ${response.status}`);
        }
        
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let currentEvent = 'token';
        let dataLines = [];
        
        setStatus('Streaming...');
        
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';
            
            for (const rawLine of lines) {
                const line = rawLine.replace(/\r$/, '');
                if (line === '') {
                    if (dataLines.length > 0) {
                        handleSseEvent(assistantMsg, currentEvent, dataLines.join('\n'));
                        currentEvent = 'token';
                        dataLines = [];
                    }
                } else if (line.startsWith('event: ')) {
                    currentEvent = line.slice(7).trim();
                } else if (line.startsWith('data: ')) {
                    dataLines.push(line.slice(6));
                } else if (line.startsWith('data:')) {
                    dataLines.push(line.slice(5));
                }
            }
        }

        if (dataLines.length > 0) {
            handleSseEvent(assistantMsg, currentEvent, dataLines.join('\n'));
        }
        
        setStatus('Ready');
        await refreshSessions();
        
    } catch (error) {
        if (error.name === 'AbortError') {
            appendToken(assistantMsg, '\n\n*[Generation stopped]*');
            setStatus('Ready');
        } else {
            console.error('Chat error:', error);
            showError(assistantMsg, error.message || 'Failed to connect to server.');
            setStatus('Error');
        }
    } finally {
        isStreaming = false;
        activeAbortController = null;
        sendBtn.disabled = false;
        stopBtn.style.display = 'none';
        queryInput.disabled = false;
        queryInput.focus();
    }
}

// --- UI Helpers ---

function setStatus(text) {
    statusEl.textContent = text;
    statusEl.className = 'status' + (text === 'Error' ? ' error' : '');
}

function autoResize() {
    queryInput.style.height = 'auto';
    queryInput.style.height = Math.min(queryInput.scrollHeight, 120) + 'px';
}

// --- Event Listeners ---

sendBtn.addEventListener('click', () => {
    sendQuery(queryInput.value);
    queryInput.value = '';
    autoResize();
});

stopBtn.addEventListener('click', () => {
    if (activeAbortController) {
        activeAbortController.abort();
    }
});

queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendQuery(queryInput.value);
        queryInput.value = '';
        autoResize();
    }
});

queryInput.addEventListener('input', autoResize);
newChatBtn.addEventListener('click', startNewChat);
deleteChatBtn.addEventListener('click', deleteCurrentSession);
sessionSelect.addEventListener('change', (e) => {
    loadSession(e.target.value);
});

docsToggleBtn.addEventListener('click', () => {
    const isOpen = docsDrawer.classList.toggle('open');
    docsDrawer.setAttribute('aria-hidden', String(!isOpen));
});

docsCloseBtn.addEventListener('click', () => {
    docsDrawer.classList.remove('open');
    docsDrawer.setAttribute('aria-hidden', 'true');
});

clearFilterBtn.addEventListener('click', () => {
    selectedSources.clear();
    refreshDocuments();
});

uploadZone.addEventListener('click', () => docUploadInput.click());
docUploadInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
        uploadDocumentFile(e.target.files[0]);
    }
});
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});
uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        uploadDocumentFile(e.dataTransfer.files[0]);
    }
});

// Initialize sessions & documents on load
(async function init() {
    if (currentSessionId) {
        await loadSession(currentSessionId);
    }
    await Promise.all([refreshSessions(), refreshDocuments()]);
    queryInput.focus();
})();
