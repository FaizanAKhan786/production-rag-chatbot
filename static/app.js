// RAG Chatbot - Multi-Turn Frontend Application
// No framework, no dependencies

const API_URL = '/chat';
const SESSIONS_URL = '/sessions';
const MAX_QUERY_LENGTH = 1000;
const STORAGE_KEY = 'rag_active_session_id';

// DOM elements
const chatArea = document.getElementById('chatArea');
const queryInput = document.getElementById('queryInput');
const sendBtn = document.getElementById('sendBtn');
const statusEl = document.getElementById('status');
const sessionSelect = document.getElementById('sessionSelect');
const newChatBtn = document.getElementById('newChatBtn');
const deleteChatBtn = document.getElementById('deleteChatBtn');

let isStreaming = false;
let currentSessionId = localStorage.getItem(STORAGE_KEY) || null;

// --- Message rendering ---

function createWelcomeElement() {
    const welcome = document.createElement('div');
    welcome.className = 'welcome-message';
    welcome.innerHTML = `
        <h2>Welcome!</h2>
        <p>Ask multi-turn questions about the indexed research papers. Follow-up questions are automatically rewritten for context-aware retrieval and grounded citations.</p>
    `;
    return welcome;
}

function createMessageElement(role, content = '') {
    const msg = document.createElement('div');
    msg.className = `message message-${role}`;
    
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    
    if (role === 'assistant') {
        const rewriteEl = document.createElement('div');
        rewriteEl.className = 'rewrite-badge';
        rewriteEl.style.display = 'none';
        bubble.appendChild(rewriteEl);

        const textEl = document.createElement('div');
        textEl.className = 'message-text';
        textEl.textContent = content;
        bubble.appendChild(textEl);
        
        const citationsEl = document.createElement('div');
        citationsEl.className = 'citations-container';
        citationsEl.style.display = 'none';
        bubble.appendChild(citationsEl);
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
    const textEl = msgEl.querySelector('.message-text');
    const dots = textEl.querySelector('.loading-dots');
    if (dots) {
        textEl.textContent = '';
    }
    textEl.textContent += token;
    scrollToBottom();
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

function showError(msgEl, errorMsg) {
    const textEl = msgEl.querySelector('.message-text');
    textEl.textContent = '';
    textEl.className = 'message-text error';
    textEl.textContent = errorMsg;
}

function scrollToBottom() {
    chatArea.scrollTop = chatArea.scrollHeight;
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
                msgEl.querySelector('.message-text').textContent = msg.content;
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
    setStatus('Thinking...');
    sendBtn.disabled = true;
    queryInput.disabled = true;
    
    addUserMessage(query);
    const assistantMsg = addAssistantMessage();
    
    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                session_id: currentSessionId,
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
        console.error('Chat error:', error);
        showError(assistantMsg, error.message || 'Failed to connect to server.');
        setStatus('Error');
    } finally {
        isStreaming = false;
        sendBtn.disabled = false;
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

// Initialize sessions on load
(async function init() {
    if (currentSessionId) {
        await loadSession(currentSessionId);
    }
    await refreshSessions();
    queryInput.focus();
})();
