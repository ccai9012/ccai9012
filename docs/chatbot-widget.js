(function () {
  'use strict';
  if (window.__CCAI9012_WIDGET_LOADED__) return;
  window.__CCAI9012_WIDGET_LOADED__ = true;

  var scriptEl = document.currentScript;
  var baseUrl = '';
  if (scriptEl && scriptEl.src) {
    baseUrl = scriptEl.src.replace(/[^/]*$/, '');
  }

  var cfg = Object.assign({
    proxyUrl: 'https://ccai9012-chat.ccai9012.workers.dev',
    kbUrl: baseUrl + 'course_kb.txt',
    model: 'deepseek-chat'
  }, window.COURSE_AI_CONFIG || {});

  var INITIAL_GREETING = 'Welcome to CCAI9012: GenAI Solutions to Global Challenges. Ask about the lecture schedule, course themes, assessment breakdown, or programming expectations.';

  var PUBLIC_SYLLABUS_PROMPT = [
    'You are the official public Course Chatbot for HKU Common Core course CCAI9012 (GenAI Solutions to Global Challenges: Using AI Creatively and Responsibly).',
    'Answer ONLY using these public course facts and NEVER use em-dashes:',
    '- Audience & Scope: Interdisciplinary HKU Common Core course open to undergraduate students from ALL faculties, not limited to Architecture or Engineering. Under the Artificial Intelligence Area of Inquiry and the Sustaining Cities, Cultures, and the Earth (SCCE) cluster.',
    '- Prerequisites: No prior coding or AI background is required. Programming with Python/Anaconda is encouraged and supported via the Installation Guide, Starter Kits, and curated datasets, while methodologically rigorous non-programming and structured LLM workflows are equally supported.',
    '- Lectures: Normally Wednesdays, 17:00-18:50, LE4, paired with small-group tutorials (Technical and Professional streams).',
    '- Format: Lectures, Tutorials & Project Work.',
    '- Three Core Pillars: I. Mechanics of AI, II. Responsibility & AI, III. Datasets & Risks of AI.',
    '- Assessment: 100% coursework, no exam. A.G General Participation 15%, A.0 Applied Exercise 20%, A.1 Case Study 20%, A.2 Course Project 45% (40% group: A.2.1 Mid-term Pecha Kucha + A.2.2 Final abstract, A4 portrait report up to 10 pages / 1,500 words, and 4-minute video; plus 5% individual reflection).',
    '- Temporal & Link Guardrails: Specific dates, deadlines, or special venues in archive notes belong to a specific semester; always remind students to verify current-semester dates, venues, sign-ups, and announcements on HKU Moodle. Never output literal "[link]" or "[here]" placeholders; refer students to the corresponding course website page.',
    '- Privacy rule: Never share personal names, emails, internal forms, grades, or attendance records. Direct students to HKU Moodle.'
  ].join('\n');

  function escapeHTML(str) {
    return String(str).replace(/[&<>"']/g, function (m) {
      return ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[m];
    });
  }

  function getLocalPublicReply(raw) {
    var q = raw.toLowerCase();
    var isZh = /[\u4e00-\u9fa5]/.test(raw);
    if (/(email|mail|contact|teacher|professor|ta\b|tutor|sign[\s-]?up|register|form|sheet|submit|deadline|due|grade|score|mark|attendance|announcement|moodle|邮箱|联系|老师|助教|报名|提交|截止|成绩|分数|考勤|通知)/i.test(q)) {
      return isZh
        ? '为保护隐私并确保信息时效，本公开页面不提供教职人员联系方式、内部报名表、提交链接、具体学期截止日期、成绩或考勤记录。请登录 HKU Moodle 查看当前学期的官方通知与相关入口。'
        : 'Personal contacts, internal sign-up sheets, submission forms, specific semester deadlines, grades, and attendance logs are not published on this public page. Please check HKU Moodle for current-semester official announcements and links.';
    }
    if (/(when|where|time|venue|room|lecture|schedule|wednesday|le4|上课|时间|地点|教室|几点|星期)/i.test(q)) {
      return isZh
        ? 'CCAI9012 的大课常规安排为每周三 17:00-18:50（地点 LE4），并配合技术与专业双轨小组 Tutorial。每周教学进度可在课程网站「Course Plan」页面查看；当前学期的具体日期、教室或展示场地请以 HKU Moodle 官方通知为准。'
        : 'CCAI9012 lectures are normally scheduled on Wednesdays from 17:00 to 18:50 in LE4, paired with small-group tutorials across Technical and Professional streams. View the weekly sequence on the Course Plan page, and verify current-semester dates or room updates on HKU Moodle.';
    }
    if (/(assess|exam|weight|project|pecha|a\.0|a\.1|a\.2|a\.g|coursework|考核|考试|评分|作业|占比|项目)/i.test(q)) {
      return isZh
        ? '本课程采用 100% 平时作业考核（无期末考试）：\n• A.G 课堂参与：15%（个人，涵盖大课、Tutorial、评图与互评）\n• A.0 应用练习：20%（个人，视觉观察、受控 VLM 测试与迭代转换）\n• A.1 案例研究：20%（个人，围绕 AI 机制、责任或数据集制作解读图解作品）\n• A.2 课程项目：45%（小组 40%：含 A.2.1 期中 Pecha Kucha 与 A.2.2 期末摘要、A4 竖版报告及 4 分钟视频；另含 5% 个人反思）。\n详细说明可在课程网站的 Assessment 页面查看，具体提交截止时间请以 HKU Moodle 为准。'
        : 'CCAI9012 is assessed 100% by coursework with no final examination:\n• A.G General Participation: 15% (individual engagement across lectures, tutorials, crits, and peer reviews)\n• A.0 Applied Exercise: 20% (individual: visual observation, controlled VLM testing, and iterative transformation)\n• A.1 Case Study: 20% (individual: one interpretative diagram artefact on Mechanics, Responsibility, or Datasets)\n• A.2 Course Project: 45% total (40% group: A.2.1 Mid-term Pecha Kucha + A.2.2 Final package of abstract, A4 portrait report up to 10 pages / 1,500 words, and 4-minute video; plus 5% Individual Reflection).\nSee the Assessment page for details, and check HKU Moodle for current-semester deadlines.';
    }
    if (/(code|coding|program|python|anaconda|prerequisite|background|beginner|experience|faculty|major|代码|编程|基础|零基础|先修|学院|专业)/i.test(q)) {
      return isZh
        ? '不需要编程或 AI 先修基础，本课程面向全校所有学院的本科生开放（不限建筑或工程专业）。课程鼓励并支持使用 Python/Anaconda 进行实践（网站提供 Installation Guide、Starter Kits 与精选数据集），同时也同等支持方法严谨的非编程或结构化 LLM 工作流。'
        : 'No prior coding or AI background is required, and CCAI9012 is open to undergraduate students from all faculties (not limited to Architecture or Engineering). Programming with Python and Anaconda is encouraged and supported via the Installation Guide, Starter Kits, and curated datasets, while methodologically rigorous non-programming and structured LLM workflows are equally supported.';
    }
    if (/(about|what|learn|pillar|module|topic|overview|ccai9012|学什么|介绍|内容|主题|模块)/i.test(q)) {
      return isZh
        ? 'CCAI9012《GenAI Solutions to Global Challenges: Using AI Creatively and Responsibly》是面向全校所有学院本科生开放的港大 Common Core 跨学科通识课程（不限建筑或工程专业），围绕三大核心支柱展开：\n01. Mechanics of AI（AI 系统机制与工作流）\n02. Responsibility & AI（伦理、公平、护栏与社会影响）\n03. Datasets & Risks（数据来源、规模规律与系统风险）。'
        : 'CCAI9012 (GenAI Solutions to Global Challenges: Using AI Creatively and Responsibly) is an interdisciplinary HKU Common Core course open to undergraduate students from all faculties, under the Artificial Intelligence Area of Inquiry and the SCCE cluster. It is structured around three core pillars:\n01. Mechanics of AI (pipelines, models, and mechanisms)\n02. Responsibility & AI (ethics, fairness, guardrails, and social impact)\n03. Datasets & Risks of AI (data provenance, scaling, and systemic risks).';
    }
    return isZh
      ? '我可以为你解答关于 CCAI9012 的公开课程信息，例如上课时间与地点、跨学科定位与三大核心支柱、100% 平时考核占比，以及零基础编程要求。内部通知与具体截止日期请以 HKU Moodle 为准。'
      : 'I can help with CCAI9012 public course information, including lecture times (Wednesdays 17:00-18:50, LE4), the three learning pillars, 100% coursework assessment, and coding expectations for students from all faculties. Please check HKU Moodle for current-semester logistics.';
  }

  function mountWidget() {
    var host = document.createElement('div');
    host.id = 'ccai9012-chatbot-root';
    document.body.appendChild(host);

    var shadow = host.attachShadow({ mode: 'open' });

    var css = [
      ':host { all: initial; font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
      '* { box-sizing: border-box; }',
      '.fab {',
      '  position: fixed; right: 24px; bottom: 24px; z-index: 2147483000;',
      '  display: inline-flex; align-items: center; gap: 9px;',
      '  height: 48px; padding: 0 18px; border-radius: 999px;',
      '  background: #004B3E; color: #FFFFFF;',
      '  border: 1.5px solid #B69356;',
      '  box-shadow: 0 12px 32px rgba(6, 31, 26, 0.28), 0 0 0 1px rgba(182, 147, 86, 0.22);',
      '  font-size: 13.5px; font-weight: 500; letter-spacing: 0.01em;',
      '  cursor: pointer; transition: transform 0.22s ease, background-color 0.22s ease, box-shadow 0.22s ease;',
      '}',
      '.fab:hover { background: #061F1A; transform: translateY(-2px); box-shadow: 0 16px 38px rgba(6, 31, 26, 0.36); }',
      '.fab svg { flex-shrink: 0; }',
      '.panel {',
      '  position: fixed; right: 24px; bottom: 84px; z-index: 2147483000;',
      '  width: 392px; max-width: calc(100vw - 32px); height: 560px; max-height: calc(100vh - 112px);',
      '  background: #FFFFFF; border: 1px solid #DCE2DF; border-radius: 16px;',
      '  box-shadow: 0 24px 64px rgba(6, 31, 26, 0.24);',
      '  display: flex; flex-direction: column; overflow: hidden;',
      '  opacity: 0; pointer-events: none; transform: translateY(12px) scale(0.98);',
      '  transform-origin: bottom right;',
      '  transition: opacity 0.22s ease, transform 0.22s cubic-bezier(0.16, 1, 0.3, 1);',
      '}',
      '.panel.is-open { opacity: 1; pointer-events: auto; transform: translateY(0) scale(1); }',
      '.head {',
      '  padding: 13px 16px; background: #061F1A; color: #FFFFFF;',
      '  border-bottom: 1px solid rgba(182, 147, 86, 0.45);',
      '  display: flex; align-items: center; justify-content: space-between; gap: 10px;',
      '}',
      '.head-left { display: flex; align-items: center; gap: 10px; min-width: 0; }',
      '.avatar {',
      '  width: 30px; height: 30px; border-radius: 50%; flex-shrink: 0;',
      '  background: #004B3E; border: 1px solid #B69356; color: #FFFFFF;',
      '  display: flex; align-items: center; justify-content: center;',
      '  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9.5px; font-weight: 600;',
      '}',
      '.title { font-size: 13.5px; font-weight: 600; color: #FFFFFF; line-height: 1.25; }',
      '.subtitle { font-size: 11px; color: rgba(255, 255, 255, 0.68); margin-top: 1px; }',
      '.head-actions { display: flex; align-items: center; gap: 6px; }',
      '.head-btn {',
      '  appearance: none; background: rgba(255, 255, 255, 0.08); color: rgba(255, 255, 255, 0.86);',
      '  border: 1px solid rgba(255, 255, 255, 0.18); border-radius: 7px;',
      '  padding: 4px 9px; font-size: 11.5px; cursor: pointer; transition: all 0.18s ease;',
      '}',
      '.head-btn:hover { background: rgba(255, 255, 255, 0.16); color: #FFFFFF; border-color: #B69356; }',
      '.messages {',
      '  flex: 1; overflow-y: auto; padding: 16px; background: #FFFFFF;',
      '  display: flex; flex-direction: column; gap: 12px;',
      '  scrollbar-width: thin; scrollbar-color: #D1D9D6 transparent;',
      '}',
      '.row-bot { display: flex; align-items: flex-start; gap: 8px; }',
      '.row-user { display: flex; justify-content: flex-end; }',
      '.mini-av {',
      '  width: 24px; height: 24px; border-radius: 50%; flex-shrink: 0; margin-top: 2px;',
      '  background: rgba(0, 75, 62, 0.1); color: #004B3E;',
      '  display: flex; align-items: center; justify-content: center;',
      '  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 8.5px; font-weight: 700;',
      '}',
      '.bubble-bot {',
      '  background: #F8F8F6; border: 1px solid #E2E6E4; color: #101816;',
      '  border-radius: 14px; border-top-left-radius: 4px;',
      '  padding: 9px 12px; font-size: 13px; line-height: 1.55; max-width: 84%; white-space: pre-line;',
      '}',
      '.bubble-user {',
      '  background: #004B3E; color: #FFFFFF;',
      '  border-radius: 14px; border-top-right-radius: 4px;',
      '  padding: 9px 12px; font-size: 13px; line-height: 1.5; max-width: 84%;',
      '}',
      '@keyframes blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0; } }',
      '.cursor {',
      '  display: inline-block; width: 2px; height: 1em; vertical-align: -0.15em;',
      '  margin-left: 2px; background: #004B3E; animation: blink 0.8s steps(2, start) infinite;',
      '}',
      '.foot { padding: 11px 14px 12px; background: #FCFCFB; border-top: 1px solid #E2E6E4; }',
      '.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }',
      '.chip {',
      '  appearance: none; background: #FFFFFF; color: #4A5954;',
      '  border: 1px solid #E2E6E4; border-radius: 999px;',
      '  padding: 5px 10px; font-size: 11.5px; cursor: pointer; transition: all 0.18s ease;',
      '}',
      '.chip:hover { border-color: #008B72; color: #004B3E; }',
      '.form { display: flex; gap: 8px; }',
      '.input {',
      '  flex: 1; min-width: 0; background: #FFFFFF; color: #101816;',
      '  border: 1px solid #D5DDD9; border-radius: 10px; padding: 9px 12px;',
      '  font-size: 13px; outline: none; transition: border-color 0.18s ease;',
      '}',
      '.input:focus { border-color: #008B72; }',
      '.send {',
      '  appearance: none; background: #004B3E; color: #FFFFFF; border: none;',
      '  border-radius: 10px; padding: 0 15px; font-size: 13px; font-weight: 500;',
      '  cursor: pointer; transition: background-color 0.18s ease; flex-shrink: 0;',
      '}',
      '.send:hover { background: #061F1A; }',
      '.note { margin: 8px 0 0; font-size: 10.5px; color: #5F6F69; text-align: center; line-height: 1.4; }',
      '@media (max-width: 480px) {',
      '  .fab { right: 16px; bottom: 16px; height: 44px; padding: 0 15px; font-size: 13px; }',
      '  .panel { right: 12px; bottom: 70px; width: calc(100vw - 24px); height: calc(100vh - 96px); }',
      '}'
    ].join('\n');

    shadow.innerHTML =
      '<style>' + css + '</style>' +
      '<div class="panel" id="panel" role="dialog" aria-label="CCAI9012 Course Chatbot" aria-hidden="true">' +
        '<div class="head">' +
          '<div class="head-left">' +
            '<div class="avatar">BOT</div>' +
            '<div>' +
              '<div class="title">CCAI9012 Course Chatbot</div>' +
              '<div class="subtitle">Public Syllabus &amp; Course Overview</div>' +
            '</div>' +
          '</div>' +
          '<div class="head-actions">' +
            '<button type="button" class="head-btn" id="resetBtn">Reset</button>' +
            '<button type="button" class="head-btn" id="closeBtn" aria-label="Minimize chatbot">✕</button>' +
          '</div>' +
        '</div>' +
        '<div class="messages" id="messages"></div>' +
        '<div class="foot">' +
          '<div class="chips" id="chips">' +
            '<button type="button" class="chip">When and where are the lectures?</button>' +
            '<button type="button" class="chip">What is CCAI9012 about?</button>' +
            '<button type="button" class="chip">How is the course assessed?</button>' +
            '<button type="button" class="chip">Do I need coding experience?</button>' +
          '</div>' +
          '<form class="form" id="form">' +
            '<input type="text" class="input" id="input" placeholder="Ask about lectures, assessment, or prerequisites..." autocomplete="off" />' +
            '<button type="submit" class="send">Send</button>' +
          '</form>' +
          '<p class="note">Public course overview only. Check HKU Moodle for internal forms, grades, or official announcements.</p>' +
        '</div>' +
      '</div>' +
      '<button type="button" class="fab" id="fab" aria-expanded="false" aria-controls="panel">' +
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
          '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>' +
        '</svg>' +
        '<span id="fabLabel">Ask CCAI9012</span>' +
      '</button>';

    var panel = shadow.getElementById('panel');
    var fab = shadow.getElementById('fab');
    var fabLabel = shadow.getElementById('fabLabel');
    var messagesEl = shadow.getElementById('messages');
    var formEl = shadow.getElementById('form');
    var inputEl = shadow.getElementById('input');
    var resetBtn = shadow.getElementById('resetBtn');
    var closeBtn = shadow.getElementById('closeBtn');

    var isOpen = false;
    var kbLoaded = false;
    var externalKbText = '';
    var chatLog = [{ role: 'bot', text: INITIAL_GREETING, streaming: false }];
    var chatApiHistory = [];
    var isChatBusy = false;
    var activeStreamId = 0;
    var activeStreamTimer = null;
    var activeAbortCtrl = null;

    function ensureKbLoaded() {
      if (kbLoaded || !cfg.kbUrl) return;
      kbLoaded = true;
      fetch(cfg.kbUrl)
        .then(function (r) { return r.ok ? r.text() : ''; })
        .then(function (t) { externalKbText = t; })
        .catch(function () {});
    }

    function setOpen(next) {
      isOpen = !!next;
      panel.classList.toggle('is-open', isOpen);
      panel.setAttribute('aria-hidden', String(!isOpen));
      fab.setAttribute('aria-expanded', String(isOpen));
      fabLabel.textContent = isOpen ? 'Close Chat' : 'Ask CCAI9012';
      if (isOpen) {
        ensureKbLoaded();
        setTimeout(function () { inputEl.focus(); }, 180);
      }
    }

    function renderMessages() {
      messagesEl.innerHTML = chatLog.map(function (m) {
        if (m.role === 'user') {
          return '<div class="row-user"><div class="bubble-user">' + escapeHTML(m.text) + '</div></div>';
        }
        var attr = m.streaming ? ' data-stream="active"' : '';
        var cursor = m.streaming ? '<span class="cursor" aria-hidden="true"></span>' : '';
        return '<div class="row-bot"><div class="mini-av">BOT</div><div class="bubble-bot"' + attr + '>' + escapeHTML(m.text) + cursor + '</div></div>';
      }).join('');
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function updateStreamBubble(text, done) {
      var el = messagesEl.querySelector('[data-stream="active"]');
      if (el) {
        el.innerHTML = escapeHTML(text) + (done ? '' : '<span class="cursor" aria-hidden="true"></span>');
        if (done) el.removeAttribute('data-stream');
      }
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function cancelActiveStream() {
      activeStreamId++;
      if (activeStreamTimer) {
        clearTimeout(activeStreamTimer);
        activeStreamTimer = null;
      }
      if (activeAbortCtrl) {
        try { activeAbortCtrl.abort(); } catch (e) {}
        activeAbortCtrl = null;
      }
      isChatBusy = false;
    }

    function streamTextLocally(fullText, botMsg, streamId, onDone) {
      var idx = 0;
      var isZh = /[\u4e00-\u9fa5]/.test(fullText);
      function step() {
        if (streamId !== activeStreamId) return;
        var chunkSize = isZh ? (Math.random() < 0.65 ? 1 : 2) : (2 + Math.floor(Math.random() * 3));
        var nextIdx = Math.min(fullText.length, idx + chunkSize);
        var slice = fullText.slice(idx, nextIdx);
        idx = nextIdx;
        botMsg.text = fullText.slice(0, idx);
        if (idx >= fullText.length) {
          botMsg.streaming = false;
          updateStreamBubble(botMsg.text, true);
          activeStreamTimer = null;
          isChatBusy = false;
          if (onDone) onDone(botMsg.text);
        } else {
          updateStreamBubble(botMsg.text, false);
          var delay = /[。！？.!?\n]/.test(slice) ? 75 : (/[，,：:;]/.test(slice) ? 45 : (isZh ? 24 : 18));
          activeStreamTimer = setTimeout(step, delay);
        }
      }
      activeStreamTimer = setTimeout(step, 160);
    }

    function sendQuery(raw) {
      var q = raw.trim();
      if (!q || isChatBusy) return;
      ensureKbLoaded();
      isChatBusy = true;
      var streamId = ++activeStreamId;

      chatLog.push({ role: 'user', text: q, streaming: false });
      var botMsg = { role: 'bot', text: '', streaming: true };
      chatLog.push(botMsg);
      renderMessages();

      if (cfg.proxyUrl && cfg.proxyUrl.trim() !== '') {
        chatApiHistory.push({ role: 'user', content: q });
        var sys = externalKbText ? PUBLIC_SYLLABUS_PROMPT + '\n\nPublic KB:\n' + externalKbText : PUBLIC_SYLLABUS_PROMPT;
        activeAbortCtrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
        var connectTimer = activeAbortCtrl ? setTimeout(function () {
          try { activeAbortCtrl.abort(); } catch (e) {}
        }, 7000) : null;

        fetch(cfg.proxyUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: activeAbortCtrl ? activeAbortCtrl.signal : undefined,
          body: JSON.stringify({
            model: cfg.model || 'deepseek-chat',
            stream: true,
            messages: [{ role: 'system', content: sys }].concat(chatApiHistory.slice(-6))
          })
        })
          .then(function (r) {
            if (connectTimer) { clearTimeout(connectTimer); connectTimer = null; }
            if (!r.ok) throw new Error('Proxy');
            var ct = (r.headers.get('content-type') || '').toLowerCase();
            if (ct.indexOf('application/json') !== -1 || !r.body || !r.body.getReader) {
              return r.json().then(function (d) {
                if (streamId !== activeStreamId) return;
                var ans = (d.choices && d.choices[0] && d.choices[0].message && d.choices[0].message.content) || d.reply || getLocalPublicReply(q);
                streamTextLocally(ans, botMsg, streamId, function (finalText) {
                  chatApiHistory.push({ role: 'assistant', content: finalText });
                });
              });
            }

            var reader = r.body.getReader();
            var decoder = new TextDecoder('utf-8');
            var buffer = '';

            function pump() {
              return reader.read().then(function (res) {
                if (streamId !== activeStreamId) {
                  try { reader.cancel(); } catch (e) {}
                  return;
                }
                if (res.done) {
                  if (!botMsg.text) {
                    streamTextLocally(getLocalPublicReply(q), botMsg, streamId);
                  } else {
                    botMsg.streaming = false;
                    updateStreamBubble(botMsg.text, true);
                    chatApiHistory.push({ role: 'assistant', content: botMsg.text });
                    activeAbortCtrl = null;
                    isChatBusy = false;
                  }
                  return;
                }

                buffer += decoder.decode(res.value, { stream: true });
                var parts = buffer.split(/\r?\n/);
                buffer = parts.pop() || '';

                for (var i = 0; i < parts.length; i++) {
                  var line = parts[i].trim();
                  if (!line || line.indexOf('data:') !== 0) continue;
                  var payload = line.slice(5).trim();
                  if (payload === '[DONE]') continue;
                  try {
                    var parsed = JSON.parse(payload);
                    var delta = (parsed.choices && parsed.choices[0] && parsed.choices[0].delta && parsed.choices[0].delta.content)
                      || parsed.delta
                      || parsed.token
                      || '';
                    if (delta) {
                      botMsg.text += delta;
                      updateStreamBubble(botMsg.text, false);
                    }
                  } catch (parseErr) {}
                }
                return pump();
              });
            }
            return pump();
          })
          .catch(function () {
            if (connectTimer) { clearTimeout(connectTimer); connectTimer = null; }
            if (streamId !== activeStreamId) return;
            activeAbortCtrl = null;
            streamTextLocally(getLocalPublicReply(q), botMsg, streamId);
          });
      } else {
        streamTextLocally(getLocalPublicReply(q), botMsg, streamId);
      }
    }

    fab.addEventListener('click', function () { setOpen(!isOpen); });
    closeBtn.addEventListener('click', function () { setOpen(false); });
    resetBtn.addEventListener('click', function () {
      cancelActiveStream();
      chatApiHistory = [];
      chatLog = [{ role: 'bot', text: 'Conversation cleared. Ask about CCAI9012 lectures, course themes, assessment breakdown, or programming expectations.', streaming: false }];
      renderMessages();
    });

    shadow.querySelectorAll('.chip').forEach(function (btn) {
      btn.addEventListener('click', function () { sendQuery(btn.textContent); });
    });

    formEl.addEventListener('submit', function (e) {
      e.preventDefault();
      sendQuery(inputEl.value);
      inputEl.value = '';
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && isOpen) setOpen(false);
    });

    renderMessages();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mountWidget);
  } else {
    mountWidget();
  }
})();
