const $ = (s) => document.querySelector(s),
  messages = $('#messages'),
  scroll = $('#scroll');
const cards = new Map(),
  cardsByMessage = new Map(),
  pollers = new Map(),
  rendered = new Map();
let videoContext = { reference_artifact_id: null, target_artifact_id: null };
const LIMIT = 1024 * 1024 * 1024,
  localFile = location.protocol === 'file:',
  HISTORY = 'ai4snow_conversations_v1';
let sid = localStorage.getItem('ai4snow_session') || crypto.randomUUID().replaceAll('-', ''),
  task = localStorage.getItem('ai4snow_task') || '',
  attachment = null,
  busy = false,
  dragDepth = 0,
  pending = null;
const histories = () => {
  try {
    return JSON.parse(localStorage.getItem(HISTORY) || '[]');
  } catch {
    return [];
  }
};
function remember(title) {
  let all = histories(),
    old = all.find((x) => x.sid === sid);
  all = all.filter((x) => x.sid !== sid);
  all.unshift({ sid, task, title: old?.title || title || '新对话', updated: Date.now() });
  localStorage.setItem(HISTORY, JSON.stringify(all.slice(0, 50)));
  loadHistory();
}
function save() {
  localStorage.setItem('ai4snow_session', sid);
  if (task) localStorage.setItem('ai4snow_task', task);
  else localStorage.removeItem('ai4snow_task');
  let all = histories(),
    i = all.findIndex((x) => x.sid === sid);
  if (i >= 0 && all[i].task !== task) {
    all[i] = { ...all[i], task };
    localStorage.setItem(HISTORY, JSON.stringify(all));
  }
  loadHistory();
}
function nearBottom() {
  return scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
}
function updateJump() {
  $('#jump').hidden = nearBottom();
}
function toBottom(smooth = false) {
  scroll.scrollTo({ top: scroll.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
}
scroll.addEventListener('scroll', updateJump);
$('#jump').onclick = () => toBottom(true);
function inlineMarkdown(text) {
  let span = document.createElement('span');
  let parts = text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g);
  for (let part of parts) {
    let node;
    if (part.startsWith('`') && part.endsWith('`')) {
      node = document.createElement('code');
      node.textContent = part.slice(1, -1);
    } else if (part.startsWith('**') && part.endsWith('**')) {
      node = document.createElement('strong');
      node.textContent = part.slice(2, -2);
    } else node = document.createTextNode(part);
    span.append(node);
  }
  return span;
}
function renderMarkdown(target, text) {
  let lines = String(text).split('\n'),
    list = null,
    code = null;
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    if (!code && line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1])) {
      let table = document.createElement('table'),
        wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      const cells = (x) =>
        x
          .trim()
          .replace(/^\||\|$/g, '')
          .split('|');
      let head = document.createElement('tr');
      for (const value of cells(line)) {
        let th = document.createElement('th');
        th.append(inlineMarkdown(value.trim()));
        head.append(th);
      }
      let thead = document.createElement('thead');
      thead.append(head);
      table.append(thead);
      i++;
      let body = document.createElement('tbody');
      while (i + 1 < lines.length && lines[i + 1].includes('|')) {
        let tr = document.createElement('tr');
        for (const value of cells(lines[++i])) {
          let td = document.createElement('td');
          td.append(inlineMarkdown(value.trim()));
          tr.append(td);
        }
        body.append(tr);
      }
      table.append(body);
      wrap.append(table);
      target.append(wrap);
      list = null;
      continue;
    }
    if (/^```/.test(line)) {
      if (code) {
        code = null;
      } else {
        let pre = document.createElement('pre');
        code = document.createElement('code');
        pre.append(code);
        target.append(pre);
      }
      list = null;
      continue;
    }
    if (code) {
      code.append(document.createTextNode(line + '\n'));
      continue;
    }
    let heading = line.match(/^(#{1,4})\s+(.+)/),
      item = line.match(/^\s*([-*]|\d+[.)])\s+(.+)/);
    if (item) {
      let tag = /\d/.test(item[1]) ? 'OL' : 'UL';
      if (!list || list.tagName !== tag) {
        list = document.createElement(tag);
        target.append(list);
      }
      let li = document.createElement('li');
      li.append(inlineMarkdown(item[2]));
      list.append(li);
      continue;
    }
    list = null;
    if (!line.trim()) {
      let gap = document.createElement('div');
      gap.className = 'paragraph-gap';
      target.append(gap);
      continue;
    }
    let el = document.createElement(heading ? 'h' + Math.min(heading[1].length + 2, 6) : 'p');
    el.append(inlineMarkdown(heading ? heading[2] : line));
    target.append(el);
  }
}
function append(text, role) {
  let follow = nearBottom();
  $('#empty').hidden = true;
  const box = document.createElement('div');
  box.className = 'message ' + role;
  if (role === 'agent') {
    let label = document.createElement('div');
    label.className = 'message-label';
    label.textContent = 'AI4Snow';
    box.append(label);
  }
  let content = document.createElement('div');
  if (role === 'agent') {
    content.className = 'markdown';
    const detailStart = text.indexOf('Observed Facts（Level 1/2）');
    if (detailStart >= 0) {
      const intro = text.slice(0, detailStart).trim();
      renderMarkdown(content, intro || '已读取这段视频的分析结果。可以回看候选转弯片段；这些视觉代理指标不能单独证明具体动作错误。');
      let details = document.createElement('details'),
        label = document.createElement('summary');
      label.textContent = '查看详细指标和候选片段';
      details.append(label);
      let detail = document.createElement('div');
      renderMarkdown(detail, text.slice(detailStart));
      details.append(detail);
      content.append(details);
    } else renderMarkdown(content, text);
  } else content.textContent = text;
  box.append(content);
  messages.append(box);
  if (follow) toBottom();
  updateJump();
  return box;
}
function size(n) {
  return n >= 1048576 ? (n / 1048576).toFixed(1) + ' MB' : (n / 1024).toFixed(0) + ' KB';
}
function choose(file) {
  if (busy) return;
  $('#error').textContent = '';
  if (!file) return;
  const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
  if (!['.mp4', '.mov'].includes(ext)) {
    $('#error').textContent = '请选择 MP4 或 MOV 视频；当前分析流程暂不支持 M4V。';
    return;
  }
  if (!file.size || file.size > LIMIT) {
    $('#error').textContent = '视频不能为空，且不能超过 1 GiB。';
    return;
  }
  attachment = { file, ext, uploaded: null, task: null };
  $('#attachmentName').textContent = file.name;
  $('#attachmentSize').textContent = size(file.size);
  $('#attachment').hidden = false;
  $('#uploadStatus').textContent = '';
  updateSend();
}
function removeAttachment() {
  attachment = null;
  $('#file').value = '';
  $('#attachment').hidden = true;
  $('#uploadStatus').textContent = '';
  $('#error').textContent = '';
  updateSend();
}
$('#add').onclick = () => $('#file').click();
$('#file').onchange = (e) => choose(e.target.files[0]);
$('#remove').onclick = removeAttachment;
const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
window.addEventListener('dragenter', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth++;
  $('#drop').classList.add('visible');
});
window.addEventListener('dragover', (e) => {
  if (hasFiles(e)) {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  }
});
window.addEventListener('dragleave', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $('#drop').classList.remove('visible');
});
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('#drop').classList.remove('visible');
  if (e.dataTransfer.files.length) choose(e.dataTransfer.files[0]);
});
window.addEventListener('blur', () => {
  dragDepth = 0;
  $('#drop').classList.remove('visible');
});
function upload(file, ext) {
  return new Promise((resolve, reject) => {
    let x = new XMLHttpRequest();
    x.open('POST', '/api/agent/uploads');
    x.timeout = 600000;
    x.setRequestHeader('Content-Type', 'application/octet-stream');
    x.setRequestHeader('X-Video-Extension', ext);
    x.upload.onprogress = (e) => {
      $('#uploadStatus').textContent = e.lengthComputable
        ? '上传中 ' + Math.round((e.loaded / e.total) * 100) + '%'
        : '上传中…';
    };
    x.onload = () => {
      let d = {};
      try {
        d = JSON.parse(x.responseText);
      } catch {}
      if (x.status >= 200 && x.status < 300) resolve(d);
      else reject(Error('上传失败：' + (d.detail || `服务器错误 (${x.status})`)));
    };
    x.onerror = () => reject(Error('上传连接中断，请检查本地服务'));
    x.ontimeout = () => reject(Error('上传超时，请检查连接后重试'));
    x.send(file);
  });
}
async function request(url, opts = {}) {
  if (localFile) throw Error('页面通过文件打开，请访问 http://127.0.0.1:8766/');
  let controller = new AbortController(),
    timer = setTimeout(() => controller.abort(), 120000),
    r;
  try {
    r = await fetch(url, { ...opts, signal: controller.signal });
  } catch (e) {
    throw Error(
      e.name === 'AbortError' ? '请求超时，请检查服务后重试' : '无法连接本地服务，请确认服务正在运行',
    );
  } finally {
    clearTimeout(timer);
  }
  let d;
  try {
    d = await r.json();
  } catch {
    throw Error('服务器返回了无法识别的响应');
  }
  if (!r.ok)
    throw Object.assign(
      Error(typeof d.detail === 'string' ? d.detail : `服务器请求失败 (${r.status})`),
      { status: r.status },
    );
  return d;
}
async function persist(id, role, content, filename = '') {
  return request(sessionURL(sid, '/messages'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message_id: id, role, content, filename }),
  });
}
function paintRoles() {
  for (const item of cards.values()) {
    let id = item.card.dataset.artifactId;
    item.ref.disabled = item.target.disabled = !id;
    item.ref.textContent = videoContext.reference_artifact_id === id ? '清除参考' : '设为参考';
    item.target.textContent = videoContext.target_artifact_id === id ? '清除目标' : '设为目标';
  }
}
async function refreshRoles(session) {
  try {
    let value = await request(sessionURL(session, '/video-context'));
    if (session === sid) {
      videoContext = value;
      paintRoles();
    }
  } catch (e) {
    if (session === sid) $('#error').textContent = '无法读取视频角色：' + e.message;
  }
}
async function chooseRole(item, role) {
  let session = sid,
    id = item.card.dataset.artifactId;
  if (!id) {
    $('#error').textContent = '该历史视频没有可绑定的资产记录。';
    return;
  }
  let key = role + '_artifact_id';
  try {
    let value = await request(sessionURL(session, '/video-context'), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role, artifact_id: videoContext[key] === id ? null : id }),
    });
    if (session === sid) {
      videoContext = value;
      paintRoles();
    }
  } catch (e) {
    if (session === sid) $('#error').textContent = '设置视频角色失败：' + e.message;
  }
}
function createCard(box, rec) {
  let item = cardsByMessage.get(rec.message_id);
  if (!item) {
    let card = document.createElement('div');
    card.className = 'status-card';
    card.dataset.messageId = rec.message_id;
    let status = document.createElement('div');
    status.className = 'status-line';
    status.textContent = '尚未提交分析';
    let summary = document.createElement('div');
    summary.className = 'summary';
    summary.textContent = rec.filename || '视频';
    let video = document.createElement('video');
    video.controls = true;
    video.playsInline = true;
    video.hidden = true;
    let controls = document.createElement('div');
    controls.className = 'video-controls';
    let ref = document.createElement('button'),
      target = document.createElement('button'),
      cancel = document.createElement('button');
    for (const b of [ref, target, cancel]) b.type = 'button';
    ref.disabled = target.disabled = true;
    ref.textContent = '设为参考';
    target.textContent = '设为目标';
    cancel.textContent = '取消分析';
    cancel.hidden = true;
    controls.append(ref, target, cancel);
    card.append(status, summary, video, controls);
    box.append(card);
    item = { card, status, summary, video, ref, target, cancel, session: sid };
    ref.onclick = () => chooseRole(item, 'reference');
    target.onclick = () => chooseRole(item, 'target');
    cancel.onclick = async () => {
      cancel.disabled = true;
      try {
        await request(taskURL(item.card.dataset.taskId, item.session), { method: 'DELETE' });
        if (!cancel.hidden) status.textContent = '正在请求取消…';
      } catch (e) {
        status.textContent = '取消失败：' + e.message;
        cancel.disabled = false;
      }
    };
    cardsByMessage.set(rec.message_id, item);
  }
  if (rec.task_id && !cards.has(rec.task_id)) {
    item.card.dataset.taskId = rec.task_id;
    item.card.dataset.artifactId = rec.artifact_id || '';
    cards.set(rec.task_id, item);
    paintRoles();
    startPoll(rec.task_id);
  }
}

function renderRecord(rec) {
  let box = rendered.get(rec.message_id);
  if (!box) {
    box = append(
      rec.content + (rec.filename ? '\n📎 ' + rec.filename : ''),
      rec.role === 'assistant' ? 'agent' : 'user',
    );
    rendered.set(rec.message_id, box);
    box.dataset.messageId = rec.message_id;
  }
  if (rec.sequence != null) box.dataset.sequence = rec.sequence;
  if ((rec.filename || rec.task_id) && !cards.has(rec.task_id)) createCard(box, rec);
}
const sessionURL = (id, path = '') => '/api/agent/sessions/' + encodeURIComponent(id) + path;
const taskURL = (id, session, path = '') =>
  '/api/agent/tasks/' + encodeURIComponent(id) + path + '?session_id=' + encodeURIComponent(session);
async function syncMessages(session) {
  const data = await request(sessionURL(session, '/messages'));
  if (session !== sid) return;
  for (const rec of data.messages) renderRecord(rec);
  return data.messages;
}
function stopPolls() {
  for (const timer of pollers.values()) clearTimeout(timer);
  pollers.clear();
  cards.clear();
  cardsByMessage.clear();
  rendered.clear();
}
const labels = {
  queued: '排队中',
  running: '正在分析视频',
  completed: '分析完成',
  failed: '分析失败',
  cancelled: '分析已取消',
};
async function updateCard(item, tracked, current) {
  const { session, status, video, card, cancel } = item;
  const job = await request(taskURL(tracked, session));
  if (!current()) return;
  status.textContent = (labels[job.state] || job.state) + (job.message ? ' · ' + job.message : '');
  cancel.hidden = !['queued', 'running'].includes(job.state);
  cancel.disabled = !!job.cancel_requested;
  if (job.state !== 'completed') return !cancel.hidden;
  if (video.hidden) {
    const m = await request(taskURL(tracked, session, '/metrics'));
    if (!current()) return;
    const score = Number.isFinite(m.sync_score) ? m.sync_score.toFixed(2) : '不可用';
    const window =
      Number.isInteger(m.analysis_window_start) && Number.isInteger(m.analysis_window_end)
        ? m.analysis_window_start + '–' + m.analysis_window_end
        : '未知';
    item.summary.textContent = '分析帧 ' + window + ' · sync_score ' + score + '（视觉代理）';
    const id = card.dataset.artifactId;
    video.preload = 'metadata';
    video.src = id
      ? '/api/agent/artifacts/' +
        encodeURIComponent(id) +
        '/video?session_id=' +
        encodeURIComponent(session)
      : taskURL(tracked, session, '/video');
    video.hidden = false;
  }
  const analysis = job.coaching;
  if (['pending', 'processing'].includes(analysis?.state)) {
    status.textContent = '分析完成 · 正在准备教练回复…';
    return true;
  }
  if (analysis?.state === 'completed' && !rendered.has(analysis.result_message_id))
    await syncMessages(session);
  status.textContent =
    {
      failed: '分析完成 · 教练回复生成失败，可继续提问',
      disabled: '分析完成 · AI 讲解未启用',
      cancelled: '分析完成 · 讲解已取消',
    }[analysis?.state] || '分析完成';
  return false;
}
// Each timer belongs to one card. Late responses cannot update a restored session.
function startPoll(tracked) {
  if (!tracked || pollers.has(tracked)) return;
  const item = cards.get(tracked);
  const current = () => item.session === sid && cards.get(tracked) === item;
  let failures = 0;
  async function poll() {
    if (!current()) return;
    let again;
    try {
      again = await updateCard(item, tracked, current);
      failures = 0;
    } catch (e) {
      if (!current()) return;
      again = ++failures < 4 && ![400, 403, 404, 422].includes(e.status);
      item.status.textContent = '查询失败 · ' + e.message + (again ? '，正在重试' : '，请刷新重试');
    }
    if (!current()) return;
    if (again) pollers.set(tracked, setTimeout(poll, 3000));
    else pollers.delete(tracked);
  }
  pollers.set(tracked, null);
  poll();
}

function loadHistory() {
  let root = $('#history');
  root.replaceChildren();
  let entries = histories();
  if (!entries.length) {
    let p = document.createElement('p');
    p.className = 'side-note';
    p.textContent = '暂无会话';
    root.append(p);
  }
  for (const x of entries) {
    let b = document.createElement('button');
    b.type = 'button';
    b.className = 'history-item' + (x.sid === sid ? ' active' : '');
    b.textContent = x.title;
    b.title = x.title;
    b.onclick = () => openSession(x);
    root.append(b);
  }
}

async function restore(session) {
  refreshRoles(session);
  try {
    const records = await syncMessages(session);
    if (!records) return;
    const { analyses } = await request(sessionURL(session, '/analyses'));
    if (sid !== session) return;
    for (const a of analyses) {
      if (cards.has(a.task_id)) continue;
      const box = append('历史视频任务（原消息位置不可确定） ' + a.filename, 'agent');
      createCard(box, {
        message_id: 'legacy-' + a.request_id,
        task_id: a.task_id,
        filename: a.filename,
      });
    }
    if (task && !cards.has(task) && !analyses.length) {
      const box = append('历史视频任务（原消息位置不可确定）', 'agent');
      createCard(box, { message_id: 'legacy-task-' + task, task_id: task, filename: '历史视频' });
    }
    if (analyses.length) {
      task = analyses.at(-1).task_id;
      save();
    }
  } catch (e) {
    if (sid === session) $('#error').textContent = '会话恢复失败：' + e.message;
  }
}
async function openSession(x) {
  if (busy) {
    $('#error').textContent = '请等待当前请求结束后再切换会话。';
    return;
  }
  stopPolls();
  pending = null;
  videoContext = {};
  sid = x.sid;
  task = x.task || '';
  save();
  messages.replaceChildren();
  $('#empty').hidden = false;
  removeAttachment();
  $('#message').value = '';
  $('#message').style.height = 'auto';
  updateSend();
  $('#sidebar').classList.remove('open');
  if (!x.fresh) await restore(sid);
  $('#message').focus();
}
const newId = () => crypto.randomUUID().replaceAll('-', '');
$('#newChat').onclick = () => openSession({ sid: newId(), fresh: true });

$('#menu').onclick = () => $('#sidebar').classList.toggle('open');
$('#closeSidebar').onclick = () => $('#sidebar').classList.remove('open');
function updateSend() {
  $('#send').disabled = localFile || busy || (!$('#message').value.trim() && !attachment);
}
$('#message').addEventListener('input', (e) => {
  e.target.style.height = 'auto';
  e.target.style.height = Math.min(e.target.scrollHeight, 200) + 'px';
  updateSend();
});
$('#message').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    $('#form').requestSubmit();
  }
});

function post(path, body) {
  return request('/api/agent/' + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}
async function sendVideo(current, question) {
  if (!current.uploaded) {
    $('#uploadStatus').textContent = '上传中…';
    current.uploaded = (await upload(current.file, current.ext)).video_path;
  }
  // Freeze the original turn across an uncertain submit. Reusing its id is safe even after completion.
  current.question ??= question;
  current.requestId ??= newId();
  const mid = current.requestId;
  const record = await persist(mid, 'user', current.question, current.file.name);
  renderRecord(record);
  const item = cardsByMessage.get(mid);
  item.status.textContent = $('#uploadStatus').textContent = '正在提交分析…';
  const job = record.task_id
    ? { id: record.task_id }
    : await post('analyze', {
        video_path: current.uploaded,
        session_id: sid,
        request_id: mid,
        original_message: current.question,
        filename: current.file.name,
      });
  current.task = task = job.id;
  save();
  removeAttachment();
  await syncMessages(sid);
}
async function sendText(question) {
  if (question !== pending?.question) pending = { messageId: newId(), question };
  const mid = pending.messageId;
  renderRecord(await persist(mid, 'user', question));
  const loading = append('正在思考…', 'agent');
  loading.classList.add('loading');
  try {
    await post('chat', {
      message: question,
      session_id: sid,
      task_id: task || undefined,
      message_id: mid,
    });
    await syncMessages(sid);
    pending = null;
  } finally {
    loading.remove();
  }
}
$('#form').onsubmit = async (e) => {
  e.preventDefault();
  const input = $('#message'),
    draft = input.value,
    current = attachment;
  if (busy || (!draft.trim() && !current) || localFile) return;
  const question = draft.trim() || '请分析这段滑雪视频。';
  if (current?.question && current.question !== question) {
    $('#error').textContent =
      '上次提交状态尚未确认。请先用原问题重试，或刷新核对任务。原问题为 ' + current.question;
    return;
  }
  busy = true;
  input.readOnly = true;
  updateSend();
  $('#add').disabled = $('#remove').disabled = true;
  $('#error').textContent = '';
  try {
    save();
    remember(question.slice(0, 40));
    if (current) {
      pending = null;
      await sendVideo(current, question);
    } else await sendText(question);
    input.value = '';
    input.style.height = 'auto';
  } catch (err) {
    let hint = '输入已保留。';
    if (current?.task) {
      hint = '视频任务已提交，刷新可恢复，请勿重新上传。';
      input.value = '';
      input.style.height = 'auto';
    } else if (current?.uploaded) {
      hint = '视频已上传，再次发送会复用原请求。';
      const item = cardsByMessage.get(current.requestId);
      if (item && !item.card.dataset.taskId) item.status.textContent = '尚未确认提交';
    }
    $('#uploadStatus').textContent = '';
    $('#error').textContent = err.message + '。' + hint;
  } finally {
    busy = false;
    input.readOnly = false;
    $('#add').disabled = $('#remove').disabled = false;
    updateSend();
    input.focus();
  }
};

if (localFile) {
  $('#health').textContent = '请使用本地服务地址';
  $('#error').textContent = '当前页面由文件打开。请访问 http://127.0.0.1:8766/ 使用聊天和上传。';
} else
  fetch('/health')
    .then((r) => {
      if (!r.ok) throw Error();
      return r.json();
    })
    .then((x) => ($('#health').textContent = x.agent_ready ? '' : '请先配置 API Key'))
    .catch(() => ($('#health').textContent = '本地服务未连接'));
loadHistory();
updateSend();
if (!localFile) restore(sid);
