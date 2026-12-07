(() => {
  let currentSession = null;
  let activeTab = "kit";
  let activeChannels = new Set([8, 9, 10, 11, 12, 13, 14, 15]);
  let fullMixAllowed = true;
  let inputMode = "full"; // "full" | "stems" | "manual"

  const $ = (id) => document.getElementById(id);
  const slots = [
    "INTRO 1", "INTRO 2", "INTRO 3", "MAIN A", "FILL IN AA", "MAIN B", "FILL IN BB",
    "MAIN C", "FILL IN CC", "MAIN D", "FILL IN DD", "BREAK", "ENDING 1", "ENDING 2", "ENDING 3",
  ];
  const instruments = ["drums", "bass", "guitar", "piano", "other", "vocals"];
  const instrumentPatterns = [
    ["drums", /(?:^|[^a-z])(?:drums?|percussion|perc|rhythm)(?:$|[^a-z])/i],
    ["bass", /(?:^|[^a-z])bass(?:$|[^a-z])/i],
    ["guitar", /(?:^|[^a-z])(?:guitar|gtr)(?:$|[^a-z])/i],
    ["piano", /(?:^|[^a-z])(?:piano|keys?|keyboard)(?:$|[^a-z])/i],
    ["vocals", /(?:^|[^a-z])(?:vocals?|voice)(?:$|[^a-z])/i],
    ["other", /(?:^|[^a-z])(?:other|pad|strings?|synth)(?:$|[^a-z])/i],
  ];
  const slotUploads = new Map(
    slots.map((slot) => [
      slot,
      Object.fromEntries(instruments.map((inst) => [inst, { file: null, bars: "", semitones: "", duration: 0 }])),
    ])
  );
  const bulkStemFiles = { drums: null, bass: null, guitar: null, piano: null, other: null, vocals: null };

  function setInputMode(mode) {
    if (mode === "full" && !fullMixAllowed) return;
    inputMode = mode;
    $("fullMixInputs").classList.toggle("hidden", mode !== "full");
    $("preStemInputs").classList.toggle("hidden", mode !== "stems");
    $("manualSlotInputs").classList.toggle("hidden", mode !== "manual");
    $("mainBarsWrap").classList.toggle("hidden", mode === "manual");

    const activeCls = "px-3 py-1 rounded bg-blue-600 text-white font-medium";
    const idleCls = "px-3 py-1 rounded bg-slate-800 text-slate-300 hover:bg-slate-700";
    const disabledCls = "px-3 py-1 rounded bg-slate-900 text-slate-600 border border-slate-800 opacity-50 cursor-not-allowed";

    $("modeFullBtn").className = !fullMixAllowed ? disabledCls : (mode === "full" ? activeCls : idleCls);
    $("modeStemBtn").className = mode === "stems" ? activeCls : idleCls;
    $("modeManualBtn").className = mode === "manual" ? activeCls : idleCls;
  }

  $("modeFullBtn").onclick = () => setInputMode("full");
  $("modeStemBtn").onclick = () => setInputMode("stems");
  $("modeManualBtn").onclick = () => setInputMode("manual");

  function inferInstrument(filename) {
    const stem = filename.replace(/\.[^.]+$/, "");
    const matches = instrumentPatterns.filter(([, pattern]) => pattern.test(stem));
    return matches.length === 1 ? matches[0][0] : "";
  }

  function estimateBars(duration) {
    const bpm = Number($("overrideBpm").value);
    if (!Number.isFinite(duration) || duration <= 0) return "No file";
    if (!Number.isFinite(bpm) || bpm <= 0) return `${duration.toFixed(1)}s · bars auto`;
    return `${duration.toFixed(1)}s · ~${Math.max(1, Math.round((duration * bpm) / 240))} bars`;
  }

  function setSlotInstrumentFile(slot, inst, file) {
    const entry = slotUploads.get(slot)[inst];
    entry.file = file;
    entry.duration = 0;
    if (file) {
      const audio = new Audio();
      audio.preload = "metadata";
      audio.onloadedmetadata = () => {
        entry.duration = audio.duration;
        renderSlotStemRows(slot);
        URL.revokeObjectURL(audio.src);
      };
      audio.onerror = () => URL.revokeObjectURL(audio.src);
      audio.src = URL.createObjectURL(file);
    }
    renderSlotStemRows(slot);
  }

  function renderSlotStemRows(slot) {
    const list = $(slotId(slot) + "_files");
    list.replaceChildren();
    const instMap = slotUploads.get(slot);
    let activeCount = 0;

    for (const inst of instruments) {
      const item = instMap[inst];
      if (item.file) activeCount += 1;

      const row = document.createElement("div");
      row.className = "manual-stem-row";

      const info = document.createElement("div");
      info.className = "manual-stem-info";
      const label = document.createElement("div");
      label.className = "manual-stem-name";
      label.textContent = `${inst[0].toUpperCase() + inst.slice(1)}${item.file ? `: ${item.file.name}` : ""}`;
      const estimate = document.createElement("div");
      estimate.className = "manual-stem-estimate";
      estimate.textContent = item.file ? estimateBars(item.duration) : "Optional — pick individual file or use Quick Drop";
      info.append(label, estimate);

      const fileInput = document.createElement("input");
      fileInput.type = "file";
      fileInput.accept = ".wav,.mp3,.m4a,.flac,audio/wav,audio/mpeg";
      fileInput.className = "manual-instrument";
      fileInput.setAttribute("aria-label", `${slot} ${inst} audio file`);
      fileInput.onchange = () => {
        const f = fileInput.files && fileInput.files[0] ? fileInput.files[0] : null;
        if (f) setSlotInstrumentFile(slot, inst, f);
      };

      const barsInput = document.createElement("input");
      barsInput.className = "manual-bars";
      barsInput.type = "number";
      barsInput.min = "0";
      barsInput.max = "64";
      barsInput.step = "1";
      barsInput.value = item.bars;
      barsInput.placeholder = "Auto";
      barsInput.title = "Bars (0 = auto-detect)";
      barsInput.setAttribute("aria-label", `Bar count override for ${slot} ${inst}`);
      barsInput.oninput = () => { item.bars = barsInput.value; };

      row.append(info, fileInput, barsInput);

      if (inst !== "drums") {
        const semiInput = document.createElement("input");
        semiInput.className = "manual-bars";
        semiInput.type = "number";
        semiInput.min = "-24";
        semiInput.max = "24";
        semiInput.step = "1";
        semiInput.value = item.semitones;
        semiInput.placeholder = "Auto st";
        semiInput.title = "Transpose semitones to C (blank = auto-detect this stem's key)";
        semiInput.setAttribute("aria-label", `Semitones override for ${slot} ${inst}`);
        semiInput.oninput = () => { item.semitones = semiInput.value; };
        row.append(semiInput);
      }

      list.appendChild(row);
    }

    const count = $(slotId(slot) + "_count");
    count.textContent = activeCount ? `${activeCount} stem${activeCount === 1 ? "" : "s"}` : "No stems";
  }

  function slotId(slot) {
    return slot.toLowerCase().replaceAll(" ", "_");
  }

  function renderSlotInputs() {
    const container = $("manualSlots");
    for (const slot of slots) {
      const details = document.createElement("details");
      details.className = "manual-slot";
      details.open = ["MAIN A", "INTRO 1"].includes(slot);
      const summary = document.createElement("summary");
      const title = document.createElement("span");
      title.textContent = slot;
      const count = document.createElement("span");
      count.id = slotId(slot) + "_count";
      count.className = "manual-slot-count";
      count.textContent = "No stems";
      summary.append(title, count);

      const input = document.createElement("input");
      input.type = "file";
      input.multiple = true;
      input.accept = ".wav,.mp3,.m4a,.flac,audio/wav,audio/mpeg";
      input.className = "manual-file-input";
      input.title = "Quick Drop: select up to 6 stems at once (auto-detected by filename)";
      input.setAttribute("aria-label", `Quick drop audio stems for ${slot}`);
      input.onchange = () => {
        const selected = Array.from(input.files || []).filter((file) => /\.(wav|mp3|m4a|flac)$/i.test(file.name));
        for (const file of selected) {
          const inst = inferInstrument(file.name);
          if (inst) {
            setSlotInstrumentFile(slot, inst, file);
          }
        }
        renderSlotStemRows(slot);
      };

      const rows = document.createElement("div");
      rows.id = slotId(slot) + "_files";
      rows.className = "manual-slot-files";
      details.append(summary, input, rows);
      container.appendChild(details);
      renderSlotStemRows(slot);
    }
  }
  renderSlotInputs();

  // Hardware status & Apple Silicon vs Intel feature gating
  fetch("/api/health")
    .then((r) => r.json())
    .then((d) => {
      fullMixAllowed = Boolean(d.full_mix_separation_enabled);
      if (fullMixAllowed) {
        $("deviceBadge").textContent = `Apple Silicon MPS Accelerated (${d.arch})`;
        setInputMode("full");
      } else {
        const hw = d.is_apple_silicon ? "Apple Silicon (MPS/Demucs unavailable)" : `Intel macOS (${d.arch || "x86_64"})`;
        $("deviceBadge").textContent = `${hw} — Limited Mode`;
        $("archLabel").textContent = d.arch || "x86_64";
        $("intelBanner").classList.remove("hidden");
        $("modeFullBtn").disabled = true;
        $("trackFiles").disabled = true;
        $("fullMixInputs").classList.add("opacity-40", "cursor-not-allowed", "pointer-events-none");
        setInputMode("stems");
      }
    })
    .catch(() => {
      $("deviceBadge").textContent = "Backend Offline";
    });

  $("bulkStems").onchange = (e) => {
    Object.keys(bulkStemFiles).forEach((k) => { bulkStemFiles[k] = null; });
    const detected = [];
    for (const file of Array.from(e.target.files || [])) {
      const inst = inferInstrument(file.name);
      if (inst && !bulkStemFiles[inst]) {
        bulkStemFiles[inst] = file;
        detected.push(`${inst}: ${file.name}`);
      }
    }
    $("bulkStemsStatus").textContent = detected.length
      ? "Auto-detected: " + detected.join(" | ")
      : "No instrument names matched; pick individual stems below.";
  };

  // Slider readouts
  $("nClusters").oninput = (e) => ($("clustersVal").textContent = e.target.value);
  $("maxDecayMs").oninput = (e) => ($("maxDecayVal").textContent = e.target.value);
  $("tailReleaseMs").oninput = (e) => ($("tailRelVal").textContent = e.target.value);

  // Run pipeline
  $("runBtn").onclick = async () => {
    const fd = new FormData();
    let endpoint = "/api/process";

    if (inputMode === "manual") {
      endpoint = "/api/process-manual";
      let importedFiles = 0;
      for (const [slot, instMap] of slotUploads) {
        for (const inst of instruments) {
          const item = instMap[inst];
          if (!item || !item.file) continue;
          const id = slotId(slot);
          fd.append(`stem__${id}__${inst}`, item.file, item.file.name);
          fd.append(`bars__${id}__${inst}`, item.bars || "");
          fd.append(`semitones__${id}__${inst}`, item.semitones || "");
          importedFiles += 1;
        }
      }
      if (!importedFiles) {
        alert("Add at least one audio stem to a style slot.");
        return;
      }
    } else if (inputMode === "full") {
      for (const f of $("trackFiles").files) fd.append("tracks", f);
      if (!$("trackFiles").files.length) {
        alert("Upload at least one full-mix audio track.");
        return;
      }
    } else {
      const stemInputs = [
        ["stem_drums", "stemDrums", "drums"],
        ["stem_bass", "stemBass", "bass"],
        ["stem_guitar", "stemGuitar", "guitar"],
        ["stem_piano", "stemPiano", "piano"],
        ["stem_other", "stemOther", "other"],
        ["stem_vocals", "stemVocals", "vocals"],
      ];
      let hasDrums = false;
      for (const [field, elId, key] of stemInputs) {
        const f = $(elId).files[0] || bulkStemFiles[key];
        if (f) {
          fd.append(field, f, f.name);
          if (key === "drums") hasDrums = true;
        }
      }
      if (!hasDrums) {
        alert("Please provide a Drums stem (via Quick Drop or Drums Stem picker).");
        return;
      }
      fd.append("main_bars", $("mainBars").value);
    }

    if (inputMode === "full") {
      fd.append("main_bars", $("mainBars").value);
    }
    fd.append("override_bpm", $("overrideBpm").value || "0");
    fd.append("song_key", $("songKey").value || "Auto");
    fd.append("n_clusters", $("nClusters").value);
    fd.append("clustering_method", $("clusterMethod").value);
    fd.append("max_decay_ms", $("maxDecayMs").value);
    fd.append("tail_release_ms", $("tailReleaseMs").value);
    fd.append("decay_curve", $("decayCurve").value);
    fd.append("quantize_grid", $("quantizeGrid").value);

    $("progressWrap").classList.remove("hidden");
    $("progressMsg").textContent = "Uploading & starting pipeline...";
    $("progressPct").textContent = "2%";
    $("progressBar").style.width = "2%";
    $("runBtn").disabled = true;

    try {
      const res = await fetch(endpoint, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      pollJob(data.job_id);
    } catch (err) {
      alert(err.message);
      $("runBtn").disabled = false;
    }
  };

  function pollJob(jobId) {
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`/api/status/${jobId}`);
        const d = await res.json();
        const pct = Math.round((d.progress || 0) * 100);
        $("progressMsg").textContent = d.message || "Processing...";
        $("progressPct").textContent = `${pct}%`;
        $("progressBar").style.width = `${pct}%`;

        if (d.status === "done") {
          clearInterval(timer);
          $("runBtn").disabled = false;
          currentSession = d.session;
          renderWorkspace();
        } else if (d.status === "error") {
          clearInterval(timer);
          $("runBtn").disabled = false;
          alert("Pipeline error: " + d.error);
        }
      } catch (e) {
        clearInterval(timer);
        $("runBtn").disabled = false;
      }
    }, 800);
  }

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.className =
          b.dataset.tab === activeTab
            ? "tab-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-blue-600 text-white"
            : "tab-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 text-slate-300 hover:bg-slate-700";
      });
      renderActiveTab();
    };
  });

  function renderWorkspace() {
    if (!currentSession) return;
    $("workspace").classList.remove("hidden");
    $("sessionMeta").textContent =
      `BPM: ${currentSession.target_bpm} | Key: ${currentSession.section_key_label} (Shift: ${currentSession.transpose_semitones >= 0 ? "+" : ""}${currentSession.transpose_semitones} st)`;
    renderKit();
    renderChannelStrip();
    renderExportTab();
    renderActiveTab();
  }

  function renderActiveTab() {
    $("tab-kit").classList.add("hidden");
    $("tab-candidates").classList.add("hidden");
    $("tab-export").classList.add("hidden");

    if (activeTab === "kit") {
      $("tab-kit").classList.remove("hidden");
    } else if (activeTab === "export") {
      $("tab-export").classList.remove("hidden");
    } else {
      $("tab-candidates").classList.remove("hidden");
      renderCandidates(activeTab);
    }
  }

  function renderKit() {
    const prevGrid = $("mainPreviewsGrid");
    if (prevGrid) {
      prevGrid.innerHTML = "";
      const previews = currentSession.main_previews || [];
      $("mainPreviewsWrap").classList.toggle("hidden", previews.length === 0);
      for (const p of previews) {
        const card = document.createElement("div");
        card.className = "bg-slate-950/80 border border-blue-900/50 rounded-lg p-3 space-y-1.5";
        card.innerHTML = `
          <div class="text-xs font-semibold text-cyan-400">${p.slot} — Reconstructed Preview</div>
          <audio controls src="${p.audio_url}" class="w-full h-8"></audio>
        `;
        prevGrid.appendChild(card);
      }
    }

    const grid = $("kitGrid");
    grid.innerHTML = "";
    for (const cl of currentSession.clusters) {
      const card = document.createElement("div");
      card.className = "bg-slate-950/80 border border-blue-900/50 rounded-lg p-3 space-y-2";
      card.innerHTML = `
        <div class="flex items-center justify-between">
          <span class="text-xs font-semibold text-cyan-400">${cl.filename}</span>
          <span class="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">Note ${cl.midi_note} (${cl.note_name})</span>
        </div>
        <div class="text-[11px] text-slate-400">
          Centroid: ${cl.centroid_hz} Hz &bull; ${cl.hit_count} hits &bull; ${cl.clean_gap_ms}ms clean gap
        </div>
        <audio controls src="${cl.audio_url}" class="w-full h-8"></audio>
      `;
      grid.appendChild(card);
    }
  }

  $("rerenderBtn").onclick = async () => {
    if (!currentSession) return;
    const res = await fetch("/api/rerender-decay", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: currentSession.session_id,
        max_decay_ms: Number($("maxDecayMs").value),
        tail_release_ms: Number($("tailReleaseMs").value),
        decay_curve: $("decayCurve").value,
      }),
    });
    if (res.ok) {
      currentSession = await res.json();
      renderKit();
    }
  };

  function renderChannelStrip() {
    const strip = $("channelStrip");
    strip.innerHTML = "";
    for (const [label, ch] of Object.entries(currentSession.channels)) {
      const btn = document.createElement("button");
      const on = activeChannels.has(ch);
      btn.type = "button";
      btn.textContent = label;
      btn.className = on
        ? "px-2 py-1 rounded bg-blue-600 text-white font-medium"
        : "px-2 py-1 rounded bg-slate-800 text-slate-500 line-through";
      btn.onclick = () => {
        if (activeChannels.has(ch)) activeChannels.delete(ch);
        else activeChannels.add(ch);
        renderChannelStrip();
      };
      strip.appendChild(btn);
    }
  }

  function renderCandidates(category) {
    const grid = $("candidateGrid");
    grid.innerHTML = "";
    const filtered = currentSession.candidates.filter((c) => c.category === category);
    if (!filtered.length) {
      grid.innerHTML = `<div class="text-sm text-slate-400">No candidates in this category.</div>`;
      return;
    }

    for (const c of filtered) {
      const card = document.createElement("div");
      card.className = "bg-slate-900/90 border border-blue-900/50 rounded-xl p-4 space-y-3";
      const badge = `<span class="px-2 py-0.5 rounded text-[10px] font-semibold bg-cyan-950 text-cyan-300 border border-cyan-700/50">${c.source_label || "Manual stems"}</span>`;
      const stemBars = Object.entries(c.stem_bars || {}).map(([name, bars]) => `${name} ${bars}b`).join(" · ");

      const slotOpts = currentSession.slots
        .map((s) => `<option value="${s}" ${currentSession.slot_assignments[s] === c.candidate_id ? "selected" : ""}>${s}</option>`)
        .join("");

      card.innerHTML = `
        <div class="flex items-start justify-between gap-2">
          <div>
            <div class="text-sm font-semibold text-white">${c.track_name} <span class="text-cyan-400">${c.timestamp_label}</span></div>
            <div class="text-xs text-slate-400">${c.bars} Bar(s) &bull; ${c.suggested_slot}</div>
            <div class="text-[11px] text-slate-500">${stemBars}</div>
          </div>
          ${badge}
        </div>
        <div class="grid grid-cols-2 gap-3 text-[11px]">
          <div>
            <div class="flex justify-between text-slate-400 mb-0.5"><span>Energy</span><span>${Math.round(c.energy_score * 100)}%</span></div>
            <div class="h-1.5 bg-slate-950 rounded-full overflow-hidden"><div class="h-full bg-cyan-400" style="width:${c.energy_score * 100}%"></div></div>
          </div>
          <div>
            <div class="flex justify-between text-slate-400 mb-0.5"><span>Density</span><span>${Math.round(c.density_score * 100)}%</span></div>
            <div class="h-1.5 bg-slate-950 rounded-full overflow-hidden"><div class="h-full bg-blue-500" style="width:${c.density_score * 100}%"></div></div>
          </div>
        </div>
        <div class="space-y-2">
          <div class="flex flex-wrap items-center gap-2">
            <button class="aud-stems-btn px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 border border-blue-900/50 text-xs font-semibold text-cyan-400" ${c.ai_generated ? "disabled" : ""}>Original Music Extract</button>
            <audio class="aud-stems-audio flex-1 h-8 hidden" controls></audio>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <button class="aud-midi-btn px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white">MIDI Replica (Kit + Instruments)</button>
            <audio class="aud-midi-audio flex-1 h-8 hidden" controls></audio>
          </div>
        </div>
        <div class="flex items-center justify-between gap-2 pt-2 border-t border-blue-900/40 text-xs">
          <span class="text-slate-400">Assign to Slot:</span>
          <select class="slot-assign bg-slate-950 border border-blue-900/50 rounded px-2 py-1 text-white">${slotOpts}</select>
        </div>
      `;

      const bindAudition = (btnSel, audioSel, mode, defaultLabel) => {
        const btn = card.querySelector(btnSel);
        const audio = card.querySelector(audioSel);
        if (!btn || btn.disabled) return;
        btn.onclick = async () => {
          btn.textContent = "Rendering...";
          const res = await fetch("/api/audition", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              session_id: currentSession.session_id,
              candidate_id: c.candidate_id,
              mode,
              active_channels: Array.from(activeChannels),
            }),
          });
          const d = await res.json();
          btn.textContent = defaultLabel;
          audio.src = d.audio_url;
          audio.classList.remove("hidden");
          audio.play();
        };
      };

      bindAudition(".aud-stems-btn", ".aud-stems-audio", "stems", "Original Music Extract");
      bindAudition(".aud-midi-btn", ".aud-midi-audio", "midi", "MIDI Replica (Kit + Instruments)");

      const slotSelect = card.querySelector(".slot-assign");
      slotSelect.onchange = (e) => {
        currentSession.slot_assignments[e.target.value] = c.candidate_id;
        renderExportTab();
      };

      grid.appendChild(card);
    }
  }

  function renderExportTab() {
    const matrix = $("slotMatrix");
    matrix.innerHTML = "";
    for (const slot of currentSession.slots) {
      const box = document.createElement("div");
      box.className = "bg-slate-950/80 border border-blue-900/50 rounded-lg p-3 space-y-1.5";
      const opts = currentSession.candidates
        .map((c) => {
          const sel = currentSession.slot_assignments[slot] === c.candidate_id ? "selected" : "";
          const tag = "[Manual]";
          return `<option value="${c.candidate_id}" ${sel}>${tag} ${c.track_name} (${c.bars}b) ${c.timestamp_label}</option>`;
        })
        .join("");
      box.innerHTML = `
        <label class="block text-xs font-semibold text-cyan-400">${slot}</label>
        <select data-slot="${slot}" class="matrix-select w-full bg-slate-900 border border-blue-900/50 rounded px-2 py-1 text-xs text-white">${opts}</select>
      `;
      box.querySelector(".matrix-select").onchange = (e) => {
        currentSession.slot_assignments[slot] = e.target.value;
      };
      matrix.appendChild(box);
    }

    const dl = $("downloadLinks");
    dl.innerHTML = `
      <a href="${currentSession.downloads.midi}" class="px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white">Download output_style.mid</a>
      <a href="${currentSession.downloads.kit_zip}" class="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-cyan-400 border border-blue-900/50">Download export_kit.zip</a>
      <a href="${currentSession.downloads.bar_map}" class="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 border border-blue-900/50">Download MIDI_to_Style_Bar_Map.txt</a>
      <a href="${currentSession.downloads.yem_guide}" class="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 border border-blue-900/50">Download YEM_mapping_guide.txt</a>
    `;

    $("barMapPreview").textContent = currentSession.bar_map_text;
    $("yemGuidePreview").textContent = currentSession.guide_text;
    initNoteEditorSelectors();
  }

  let editorNotesByChannel = {};
  let selectedNoteIndex = -1;
  let webAudioCtx = null;

  function playSingleEvent(ch, noteObj) {
    if (!noteObj) return;
    if (String(ch) === "9") {
      const cl = (currentSession.clusters || []).find((c) => Number(c.midi_note) === Number(noteObj.midi_note));
      if (cl && cl.audio_url) {
        const a = new Audio(cl.audio_url);
        a.volume = Math.max(0.1, Math.min(1.0, (noteObj.velocity || 100) / 127));
        a.play().catch(() => {});
        return;
      }
    }
    // Instant 0ms WebAudio preview for melodic notes
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    if (!webAudioCtx) webAudioCtx = new Ctx();
    if (webAudioCtx.state === "suspended") webAudioCtx.resume();
    const now = webAudioCtx.currentTime;
    const freq = 440 * Math.pow(2, (Number(noteObj.midi_note) - 69) / 12);
    const osc = webAudioCtx.createOscillator();
    const gain = webAudioCtx.createGain();
    osc.type = String(ch) === "10" ? "triangle" : "sine";
    osc.frequency.setValueAtTime(freq, now);
    const peak = Math.max(0.05, Math.min(0.45, ((noteObj.velocity || 100) / 127) * 0.35));
    const dur = Math.max(0.15, Math.min(0.8, Number(noteObj.duration_sec) || 0.35));
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(peak, now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
    osc.connect(gain);
    gain.connect(webAudioCtx.destination);
    osc.start(now);
    osc.stop(now + dur + 0.02);
  }

  function initNoteEditorSelectors() {
    const slotSel = $("noteEditorSlot");
    if (!slotSel || !currentSession) return;
    const prevVal = slotSel.value;
    slotSel.innerHTML = "";
    const activeSlots = Object.keys(currentSession.slot_assignments || {});
    for (const s of activeSlots) {
      slotSel.add(new Option(s, s));
    }
    if (prevVal && activeSlots.includes(prevVal)) slotSel.value = prevVal;
    loadNotesForSelectedSlot();
  }

  async function loadNotesForSelectedSlot() {
    const slot = $("noteEditorSlot").value;
    const cid = currentSession && currentSession.slot_assignments ? currentSession.slot_assignments[slot] : null;
    if (!cid) return;
    const res = await fetch(`/api/notes/${currentSession.session_id}/${cid}`);
    if (!res.ok) return;
    const data = await res.json();
    editorNotesByChannel = data.notes_by_channel || {};
    selectedNoteIndex = 0;
    renderNoteEditorRows();
  }

  function selectNoteRow(idx, shouldPlay = true) {
    const ch = $("noteEditorChannel").value;
    const notes = editorNotesByChannel[ch] || [];
    if (!notes.length) {
      selectedNoteIndex = -1;
      return;
    }
    selectedNoteIndex = Math.max(0, Math.min(notes.length - 1, idx));
    renderNoteEditorRows();
    const rowEl = $("noteEditorList").children[selectedNoteIndex];
    if (rowEl) rowEl.scrollIntoView({ block: "nearest" });
    if (shouldPlay) playSingleEvent(ch, notes[selectedNoteIndex]);
  }

  function renderNoteEditorRows() {
    const list = $("noteEditorList");
    const ch = $("noteEditorChannel").value;
    const notes = editorNotesByChannel[ch] || [];
    list.replaceChildren();
    if (!notes.length) {
      selectedNoteIndex = -1;
      list.innerHTML = `<div class="text-xs text-slate-500 py-2">No notes on this channel in ${$("noteEditorSlot").value}.</div>`;
      return;
    }
    if (selectedNoteIndex >= notes.length) selectedNoteIndex = notes.length - 1;

    const beatSec = 60.0 / (currentSession.target_bpm || 120.0);
    notes.forEach((n, idx) => {
      const isSelected = idx === selectedNoteIndex;
      const row = document.createElement("div");
      row.className = isSelected
        ? "grid grid-cols-12 items-center gap-2 bg-slate-800 border border-cyan-700/50 rounded px-2.5 py-1.5 text-xs"
        : "grid grid-cols-12 items-center gap-2 bg-slate-900/90 border border-blue-900/40 rounded px-2.5 py-1.5 text-xs";
      row.onclick = (e) => {
        if (["INPUT", "SELECT", "BUTTON"].includes(e.target.tagName)) return;
        selectNoteRow(idx, true);
      };

      const barNum = Math.floor(n.beat / 4) + 1;
      const beatWhole = Math.floor(n.beat % 4) + 1;
      const tickVal = Math.round((n.beat - Math.floor(n.beat)) * 480);
      const timeLabel = document.createElement("span");
      timeLabel.className = "col-span-3 text-cyan-400 font-medium";
      timeLabel.textContent = `${String(barNum).padStart(3, "0")} : ${beatWhole} : ${String(tickVal).padStart(3, "0")}`;

      let pitchEl;
      if (ch === "9" && currentSession.clusters && currentSession.clusters.length) {
        pitchEl = document.createElement("select");
        pitchEl.className = "col-span-4 bg-slate-950 border border-blue-900/50 rounded px-2 py-1 text-xs text-white";
        for (const cl of currentSession.clusters) {
          pitchEl.add(new Option(`${cl.midi_note} (${cl.note_name}) — ${cl.filename}`, String(cl.midi_note)));
        }
        pitchEl.value = String(n.midi_note);
        pitchEl.onchange = () => {
          n.midi_note = Number(pitchEl.value);
          playSingleEvent(ch, n);
        };
      } else {
        pitchEl = document.createElement("input");
        pitchEl.type = "number";
        pitchEl.min = "0";
        pitchEl.max = "127";
        pitchEl.value = n.midi_note;
        pitchEl.className = "col-span-4 bg-slate-950 border border-blue-900/50 rounded px-2 py-1 text-xs text-white";
        pitchEl.title = "MIDI Note";
        pitchEl.onchange = () => {
          n.midi_note = Number(pitchEl.value);
          playSingleEvent(ch, n);
        };
      }

      const beatInput = document.createElement("input");
      beatInput.type = "number";
      beatInput.step = "0.25";
      beatInput.min = "0";
      beatInput.value = Number(n.beat).toFixed(2);
      beatInput.className = "col-span-2 bg-slate-950 border border-blue-900/50 rounded px-2 py-1 text-xs text-white";
      beatInput.title = "Beat offset";
      beatInput.onchange = () => {
        n.beat = Math.max(0, Number(beatInput.value));
        n.time_sec = n.beat * beatSec;
        const bNum = Math.floor(n.beat / 4) + 1;
        const bWh = Math.floor(n.beat % 4) + 1;
        const tk = Math.round((n.beat - Math.floor(n.beat)) * 480);
        timeLabel.textContent = `${String(bNum).padStart(3, "0")} : ${bWh} : ${String(tk).padStart(3, "0")}`;
      };

      const velInput = document.createElement("input");
      velInput.type = "number";
      velInput.min = "1";
      velInput.max = "127";
      velInput.value = n.velocity;
      velInput.className = "col-span-1 bg-slate-950 border border-blue-900/50 rounded px-1.5 py-1 text-xs text-white";
      velInput.title = "Velocity";
      velInput.onchange = () => { n.velocity = Number(velInput.value); };

      const actions = document.createElement("div");
      actions.className = "col-span-2 flex gap-1.5";
      const hearBtn = document.createElement("button");
      hearBtn.type = "button";
      hearBtn.className = "px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-cyan-400 text-xs";
      hearBtn.textContent = "▶";
      hearBtn.title = "Hear this note";
      hearBtn.onclick = () => selectNoteRow(idx, true);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-amber-300 font-semibold";
      delBtn.textContent = "×";
      delBtn.title = "Delete note";
      delBtn.onclick = () => {
        notes.splice(idx, 1);
        renderNoteEditorRows();
      };
      actions.append(hearBtn, delBtn);

      row.append(timeLabel, pitchEl, beatInput, velInput, actions);
      list.appendChild(row);
    });
  }

  $("noteEditorSlot").onchange = loadNotesForSelectedSlot;
  $("noteEditorChannel").onchange = () => {
    selectedNoteIndex = 0;
    renderNoteEditorRows();
  };

  $("notePrevBtn").onclick = () => selectNoteRow(selectedNoteIndex - 1, true);
  $("noteNextBtn").onclick = () => selectNoteRow(selectedNoteIndex + 1, true);
  $("noteEditorList").onkeydown = (e) => {
    if (e.key === "ArrowUp") {
      e.preventDefault();
      selectNoteRow(selectedNoteIndex - 1, true);
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      selectNoteRow(selectedNoteIndex + 1, true);
    }
  };

  $("noteCleanQuietBtn").onclick = () => {
    const ch = $("noteEditorChannel").value;
    const notes = editorNotesByChannel[ch] || [];
    editorNotesByChannel[ch] = notes.filter((n) => n.velocity >= 85);
    selectedNoteIndex = 0;
    renderNoteEditorRows();
  };

  $("addNoteBtn").onclick = () => {
    const ch = $("noteEditorChannel").value;
    const beat = Math.max(0, Number($("addNoteBeat").value) || 0);
    const beatSec = 60.0 / (currentSession.target_bpm || 120.0);
    if (!editorNotesByChannel[ch]) editorNotesByChannel[ch] = [];
    const newNote = {
      beat,
      time_sec: beat * beatSec,
      midi_note: Math.max(0, Math.min(127, Number($("addNotePitch").value) || 36)),
      velocity: Math.max(1, Math.min(127, Number($("addNoteVel").value) || 100)),
      duration_sec: beatSec * 0.5,
    };
    editorNotesByChannel[ch].push(newNote);
    editorNotesByChannel[ch].sort((a, b) => a.time_sec - b.time_sec);
    selectedNoteIndex = editorNotesByChannel[ch].indexOf(newNote);
    renderNoteEditorRows();
    playSingleEvent(ch, newNote);
  };

  async function saveEditedNotes() {
    const slot = $("noteEditorSlot").value;
    const cid = currentSession.slot_assignments[slot];
    const ch = Number($("noteEditorChannel").value);
    const notes = editorNotesByChannel[String(ch)] || [];
    const res = await fetch("/api/notes/update", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: currentSession.session_id,
        candidate_id: cid,
        channel: ch,
        notes,
      }),
    });
    if (res.ok) {
      currentSession = await res.json();
      renderKit();
      renderExportTab();
    }
  }

  $("noteSaveBtn").onclick = async () => {
    $("noteSaveBtn").textContent = "Saving...";
    await saveEditedNotes();
    $("noteSaveBtn").textContent = "Save & Rebuild MIDI";
  };

  async function playSectionFromEditor(soloCurrentChannel) {
    await saveEditedNotes();
    const slot = $("noteEditorSlot").value;
    const cid = currentSession.slot_assignments[slot];
    const chList = soloCurrentChannel ? [Number($("noteEditorChannel").value)] : Array.from(activeChannels);
    const res = await fetch("/api/audition", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: currentSession.session_id,
        candidate_id: cid,
        mode: "midi",
        active_channels: chList,
      }),
    });
    if (res.ok) {
      const d = await res.json();
      const aud = $("noteEditorAudio");
      aud.src = d.audio_url;
      aud.classList.remove("hidden");
      aud.play();
    }
  }

  $("notePlayBeatBtn").onclick = () => playSectionFromEditor(false);
  $("notePlaySoloBtn").onclick = () => playSectionFromEditor(true);
  $("noteStopBtn").onclick = () => {
    const aud = $("noteEditorAudio");
    aud.pause();
    aud.currentTime = 0;
  };

  $("exportBtn").onclick = async () => {
    if (!currentSession) return;
    const res = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: currentSession.session_id,
        slot_assignments: currentSession.slot_assignments,
      }),
    });
    if (res.ok) {
      currentSession = await res.json();
      renderExportTab();
    }
  };
})();
