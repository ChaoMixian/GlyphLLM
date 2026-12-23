(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const punctuation = new Set([".", ",", "!", "?"]);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const dom = {
    prompt: $("#prompt"),
    sentence: $("#sentence"),
    ghost: $("#ghost-word"),
    tokenCount: $("#token-count"),
    auto: $("#auto-mode"),
    autoState: $("#auto-state"),
    status: $("#status-label"),
    nextToken: $("#next-token"),
    nextSource: $("#next-source"),
    step: $("#step-button"),
    stop: $("#stop-button"),
    probe: $("#font-probe"),
    seedButtons: $("#seed-buttons"),
  };

  const state = {
    model: null,
    promptTokens: [],
    generated: [],
    prediction: null,
    fallbackIndex: null,
    autoTimer: 0,
    autoRunning: false,
    complete: false,
  };

  function tokenize(text) {
    return (text.toLowerCase().match(/[a-z]+(?:'[a-z]+)?|[.,!?]/g) || []).filter(Boolean);
  }

  function appendTextToken(container, token, previous) {
    if (previous && !punctuation.has(token)) container.append(document.createTextNode(" "));
    const word = document.createElement("span");
    word.className = "word";
    word.textContent = token;
    container.append(word);
    return word;
  }

  function routeFor(tokens) {
    if (!state.model || !tokens.length) return null;
    const last = tokens[tokens.length - 1];
    if (last === ".") return null;
    if (tokens.length >= 2) {
      const key = `${tokens[tokens.length - 2]} ${last}`;
      const transition = state.model.bigrams[key];
      if (transition) {
        return {
          word: transition.next,
          palette: transition.palette,
          source: `${key} → ${transition.next}`,
          kind: "bigram",
        };
      }
    }
    const transition = state.model.starts[last];
    if (transition) {
      return {
        word: transition.next,
        palette: transition.palette,
        source: `${last} → ${transition.next}`,
        kind: "start",
      };
    }
    return null;
  }

  function fallbackPrediction() {
    if (state.fallbackIndex === null) return null;
    const word = state.model.fallback[state.fallbackIndex];
    if (!word) return null;
    return {
      word,
      palette: 5,
      source: `fallback ${state.fallbackIndex + 1}`,
      kind: "fallback",
    };
  }

  function recalculatePrediction() {
    if (state.fallbackIndex !== null) {
      state.prediction = fallbackPrediction();
    } else {
      state.prediction = routeFor([...state.promptTokens, ...state.generated.map((item) => item.word)]);
    }
    state.complete = !state.prediction;
  }

  function appendVisualSpace(previous) {
    if (previous && !punctuation.has(previous)) {
      dom.sentence.append(document.createTextNode(" "));
    }
  }

  function renderSentence(newWordIndex = -1) {
    dom.sentence.replaceChildren();
    let previous = null;
    for (const token of state.promptTokens) {
      appendVisualSpace(previous);
      const span = document.createElement("span");
      span.className = "word prompt-word";
      span.textContent = token;
      dom.sentence.append(span);
      previous = token;
    }
    state.generated.forEach((item, index) => {
      appendVisualSpace(previous);
      const span = document.createElement("span");
      span.className = `word generated-word palette-${item.palette}${index === newWordIndex ? " is-new" : ""}`;
      span.textContent = item.word;
      dom.sentence.append(span);
      previous = item.word;
    });
    if (state.prediction) {
      appendVisualSpace(previous);
      const ghost = document.createElement("span");
      ghost.id = "ghost-word";
      ghost.className = `ghost-word palette-${state.prediction.palette}`;
      ghost.textContent = state.prediction.word;
      dom.sentence.append(ghost);
    }
    const caret = document.createElement("span");
    caret.className = "caret";
    caret.setAttribute("aria-hidden", "true");
    dom.sentence.append(caret);
    dom.tokenCount.textContent = `${state.promptTokens.length + state.generated.length} TOKENS`;
    updatePredictionUI();
  }

  function updatePredictionUI() {
    if (state.prediction) {
      dom.nextToken.textContent = state.prediction.word;
      dom.nextSource.textContent = state.prediction.source;
      dom.step.disabled = false;
    } else {
      dom.nextToken.textContent = "Complete";
      dom.nextSource.textContent = "Sentence reached its final period";
      dom.step.disabled = true;
    }
    updateFontProbe();
  }

  function updateFontProbe() {
    const all = [...state.promptTokens, ...state.generated.map((item) => item.word)];
    if (!all.length) {
      dom.probe.value = "_";
      dom.probe.scrollLeft = 0;
      return;
    }
    const last = all[all.length - 1];
    if (last === "." || all.length === 1) {
      dom.probe.value = `${last} > _`;
    } else {
      dom.probe.value = `${all[all.length - 2]} ${last} > _`;
    }
    dom.probe.scrollLeft = 0;
  }

  function setStatus(text, mode = "ready") {
    dom.status.textContent = text;
    dom.status.dataset.mode = mode;
  }

  function clearAutoTimer() {
    window.clearTimeout(state.autoTimer);
    state.autoTimer = 0;
  }

  function stopAuto({ updateToggle = false } = {}) {
    clearAutoTimer();
    state.autoRunning = false;
    dom.stop.disabled = true;
    if (updateToggle) dom.auto.checked = false;
    dom.autoState.textContent = dom.auto.checked ? "On" : "Off";
    if (state.model) setStatus(state.complete ? "SENTENCE COMPLETE" : "PREDICTION PAUSED", "ready");
  }

  function scheduleAuto(delay = 560) {
    clearAutoTimer();
    if (!dom.auto.checked || !state.prediction) return;
    state.autoRunning = true;
    dom.stop.disabled = false;
    dom.autoState.textContent = "On";
    setStatus("AUTO WRITING", "running");
    state.autoTimer = window.setTimeout(() => {
      if (!dom.auto.checked || !state.prediction) {
        stopAuto();
        return;
      }
      insertNextWord();
      if (state.prediction) scheduleAuto(620);
      else stopAuto();
    }, delay);
  }

  function insertNextWord() {
    if (!state.prediction) return;
    const prediction = state.prediction;
    state.generated.push({
      word: prediction.word,
      palette: prediction.palette,
    });
    if (state.fallbackIndex !== null) {
      state.fallbackIndex += 1;
    }
    recalculatePrediction();
    renderSentence(state.generated.length - 1);
    if (reduceMotion) {
      dom.sentence.querySelector(".is-new")?.classList.remove("is-new");
    }
    if (state.complete) {
      setStatus("SENTENCE COMPLETE", "complete");
    }
  }

  function resetCompletion({ autoStart = false } = {}) {
    stopAuto();
    state.promptTokens = tokenize(dom.prompt.value);
    state.generated = [];
    state.fallbackIndex = null;
    state.complete = false;
    const initialRoute = routeFor(state.promptTokens);
    if (!initialRoute && state.promptTokens.length && state.promptTokens.at(-1) !== ".") {
      state.fallbackIndex = 0;
    }
    recalculatePrediction();
    renderSentence();
    state.autoRunning = false;
    dom.stop.disabled = true;
    dom.autoState.textContent = dom.auto.checked ? "On" : "Off";
    if (!state.promptTokens.length) {
      setStatus("WAITING FOR A SEED", "ready");
    } else if (state.complete) {
      setStatus("SENTENCE COMPLETE", "complete");
    } else {
      setStatus(dom.auto.checked ? "STARTING AUTO" : "PREDICTION READY", "ready");
    }
    if (autoStart && dom.auto.checked && state.prediction) scheduleAuto(520);
  }

  async function loadModel() {
    try {
      const response = await fetch("language-model.json", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error(`model request failed: ${response.status}`);
      state.model = await response.json();
      resetCompletion();
    } catch (error) {
      console.error(error);
      setStatus("MODEL UNAVAILABLE", "error");
      dom.nextToken.textContent = "—";
      dom.nextSource.textContent = "Could not load language-model.json";
      dom.step.disabled = true;
      dom.auto.disabled = true;
    }
  }

  dom.prompt.addEventListener("input", () => {
    resetCompletion({ autoStart: true });
  });

  dom.prompt.addEventListener("keydown", (event) => {
    if (event.key !== "Tab" || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) return;
    if (!state.prediction) return;
    event.preventDefault();
    if (dom.auto.checked) stopAuto({ updateToggle: true });
    insertNextWord();
    dom.prompt.focus();
  });

  dom.auto.addEventListener("change", () => {
    if (dom.auto.checked) {
      if (!state.prediction) resetCompletion();
      scheduleAuto(480);
    } else {
      stopAuto();
      setStatus(state.complete ? "SENTENCE COMPLETE" : "PREDICTION READY", "ready");
    }
  });

  dom.step.addEventListener("click", () => {
    if (dom.auto.checked) stopAuto({ updateToggle: true });
    insertNextWord();
    dom.prompt.focus();
  });

  dom.stop.addEventListener("click", () => {
    stopAuto({ updateToggle: true });
    setStatus(state.complete ? "SENTENCE COMPLETE" : "PREDICTION READY", "ready");
  });

  dom.seedButtons.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-seed]");
    if (!button) return;
    dom.prompt.value = button.dataset.seed;
    resetCompletion({ autoStart: true });
    dom.prompt.focus();
  });

  loadModel();
})();
