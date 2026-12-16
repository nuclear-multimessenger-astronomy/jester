/*
 * User interface of the jester configuration builder. All logic that turns
 * the state into files lives in builder_core.js; this file only draws inputs,
 * writes user edits into the state and refreshes the output panel.
 */
(function () {
  "use strict";

  const core = window.JesterBuilderCore;
  const data = window.JESTER_BUILDER_DATA;
  // Bump the version when the builder defaults change, so that a saved state
  // does not hide the new defaults.
  const STORAGE_KEY = "jester-config-builder-v2";
  const DOCS = "../";

  // ------------------------------------------------------------------ texts
  const doc = (path) => DOCS + path;

  const EOS_INFO = {
    metamodel: ["Metamodel", "Nuclear empirical parameters describe the EOS up to high density.", "overview/eos/metamodel.html"],
    metamodel_cse: ["Metamodel + CSE", "Metamodel up to a break density, then a flexible speed-of-sound extension.", "overview/eos/metamodel_cse.html"],
    metamodel_peak_cse: ["Metamodel + peakCSE", "Metamodel, then a speed of sound with a Gaussian peak and a logistic tail.", "overview/eos/metamodel_peakcse.html"],
    spectral: ["Spectral", "Lindblom's spectral expansion of the adiabatic index, as in LALSuite.", "overview/eos/spectral.html"],
  };
  const TOV_INFO = {
    gr: ["General relativity", "The standard Tolman-Oppenheimer-Volkoff equations.", "overview/tov/gr.html"],
    anisotropy: ["Pressure anisotropy", "Phenomenological beyond-GR anisotropy, with couplings sampled in the prior.", "overview/tov/anisotropy.html"],
  };
  const SAMPLER_INFO = {
    "smc-rw": ["Sequential Monte Carlo", "Tempered SMC with a random-walk kernel. The default, and the fastest choice.", "overview/samplers/smc.html"],
    "blackjax-ns-aw": ["Nested sampling", "For Bayesian evidences and model comparison. Experimental.", "overview/samplers/nested_sampling.html"],
  };
  const LIKELIHOOD_INFO = {
    constraints_eos: ["EOS sanity checks", "Rejects EOSs that break causality, are unstable, or have a decreasing pressure. Keep this on.", "inference/yaml_reference.html"],
    constraints_tov: ["TOV failures", "Rejects EOSs for which the TOV solver fails.", "inference/yaml_reference.html"],
    constraints_esym: ["Symmetry energy", "Rejects metamodels with a negative symmetry energy. Metamodel EOSs only.", "inference/yaml_reference.html"],
    constraints_gamma: ["Spectral bounds", "Keeps the adiabatic index of the spectral EOS within [0.6, 4.5]. Spectral EOS only.", "inference/yaml_reference.html"],
    chieft: ["Chiral EFT", "Pressure band of chiral effective field theory at low densities. CSE metamodel EOSs only.", "overview/likelihoods/chieft.html"],
    radio: ["Radio timing", "Gaussian mass measurements of heavy pulsars bound the maximum mass.", "overview/likelihoods/radio.html"],
    nicer: ["NICER", "Mass-radius posteriors from X-ray pulse-profile modelling.", "overview/likelihoods/nicer.html"],
    gw: ["Gravitational waves", "Tidal deformabilities of binary neutron star mergers.", "overview/likelihoods/gw.html"],
    mock_mr: ["Mock mass-radius", "Synthetic Gaussian mass-radius measurements of your own design.", "overview/likelihoods/mock_mr.html"],
    zero: ["Prior only", "A flat likelihood: sample the prior to see what it implies.", "inference/yaml_reference.html"],
  };
  const GW_EVENT_INFO = {
    GW170817: "The first binary neutron star merger, seen by LIGO and Virgo with an electromagnetic counterpart in 2017.",
    GW190425: "A heavy binary neutron star merger seen by LIGO Livingston in 2019. Its tidal constraint is weak.",
  };
  const NICER_INFO = {
    j0030: "An isolated 1.4 solar-mass pulsar, the first NICER target.",
    j0437: "The nearest and brightest millisecond pulsar, with a mass known from radio timing.",
    j0614: "A pulsar of about 1.4 solar masses with a small radius.",
    j0740: "The heaviest pulsar with a NICER radius, at about 2.07 solar masses.",
    j1614: "A heavy pulsar of 1.94 solar masses.",
  };

  // Documentation pages linked from the help text of a field.
  const HINT_DOCS = {
    crust_name: "overview/eos/crust.html",
  };
  // Short help texts. Fields without one show the first sentence of their
  // description in the schema.
  const HINTS = {
    "general.seed": "Random seed of the run.",
    dry_run: "Set everything up, but do not sample.",
    validate_only: "Only check the configuration.",
    debug_nans: "Let JAX stop at the first NaN. Slow, for debugging.",
    crust_name: "Crust model glued below the core.",
    ndat_metamodel: "Grid points of the metamodel.",
    nmax_nsat: "Highest density of the EOS, in units of n_sat.",
    nmin_MM_nsat: "Lowest density of the metamodel, in units of n_sat.",
    nb_CSE: "Grid points of the speed-of-sound extension.",
    ndat_CSE: "Density grid points of the CSE region.",
    max_nbreak_nsat: "Upper bound on the break density, in units of n_sat. Empty means the prior bound.",
    n_points_high: "Grid points at high density.",
    reparametrized: "Sample whitened coefficients centred on a radio-timing fit.",
    sigma_scale: "Widening of the whitened prior (reparametrized only).",
    min_nsat_TOV: "Lowest central density, in units of n_sat.",
    ndat_TOV: "Points of the TOV integration.",
    nb_masses: "Stars per mass-radius family.",
    N_masses_evaluation: "Mass samples in the Monte Carlo sum. More is more accurate and slower.",
    N_masses_batch_size: "Mass samples evaluated at once. Affects speed and memory only.",
    use_float32: "Evaluate the flows in single precision: faster on a GPU.",
    nb_n: "Densities checked against the chiEFT band.",
    n_particles: "Number of SMC particles.",
    n_mcmc_steps: "Random-walk steps per tempering level.",
    target_ess: "Effective sample size kept at each tempering level.",
    random_walk_sigma: "Scale of the random-walk proposal.",
    adaptive_step_size: "Tune the step size to an acceptance rate. Useful for sharp posteriors.",
    target_acceptance_rate: "Target of the adaptive step size.",
    n_pretune_steps: "Steps that tune the step size before tempering starts.",
    cache_loglikelihood: "Store each particle's log likelihood instead of recomputing it.",
    n_eos_samples: "Posterior EOSs saved with their M-R-Λ curves.",
    output_dir: "Where results and plots go.",
    log_prob_batch_size: "Batch size when evaluating the final samples.",
    n_live: "Number of live points.",
    n_delete_frac: "Fraction of live points replaced per iteration.",
    n_target: "Target number of accepted MCMC steps.",
    max_mcmc: "Maximum MCMC steps per iteration.",
    max_proposals: "Maximum proposals per MCMC step.",
    termination_dlogz: "Stop when the remaining evidence is below this.",
    enabled: "Make plots after sampling.",
    make_cornerplot: "Corner plot of the EOS parameters.",
    make_massradius: "Mass-radius curves.",
    make_masslambda: "Mass-tidal deformability curves.",
    make_pressuredensity: "Pressure-density curves.",
    make_histograms: "Histograms of derived quantities.",
    make_cs2: "Speed of sound against density.",
    make_contours: "Credible bands of radius and pressure.",
    plot_format: "Choose png to see plots inside Colab.",
    prior_dir: "Directory of a prior run to compare with.",
    injection_eos_path: "NPZ file of an injected EOS to overlay.",
  };

  // ------------------------------------------------------------------ state
  const DEFAULTS = core.defaultState(data);
  let state = loadState();
  const invalid = new Set();

  function mergeInto(target, saved) {
    if (saved === null || typeof saved !== "object" || Array.isArray(saved)) return;
    for (const key of Object.keys(target)) {
      if (!(key in saved)) continue;
      const t = target[key];
      const s = saved[key];
      if (Array.isArray(t)) target[key] = Array.isArray(s) ? s : t;
      else if (t !== null && typeof t === "object") mergeInto(t, s);
      else if (s === null || typeof s === typeof t || t === null) target[key] = s;
    }
  }

  function loadState() {
    const fresh = core.defaultState(data);
    try {
      const saved = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "null");
      if (saved) mergeInto(fresh, saved);
    } catch (e) {
      /* ignore broken storage */
    }
    return fresh;
  }

  function saveState() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (e) {
      /* storage may be disabled */
    }
  }

  // ------------------------------------------------------------------ DOM helpers
  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "html") el.innerHTML = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      el.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return el;
  }

  const docLink = (path, text = "Docs") =>
    h("a", { class: "jcb-doclink", href: doc(path), target: "_blank", rel: "noopener", title: "Opens in a new tab" }, `${text} ↗`);

  function hintOf(name, field, context) {
    const hint = HINTS[`${context}.${name}`] || HINTS[name];
    if (hint) return hint;
    const d = field.description || "";
    const first = d.split(/(?<=\.)\s/)[0];
    return first.length > 140 ? first.slice(0, 137) + "..." : first;
  }

  function parseInput(text, field) {
    const s = text.trim();
    if (s === "") return field.nullable ? { ok: true, value: null } : { ok: false };
    if (field.kind === "int") return /^[-+]?\d+$/.test(s) ? { ok: true, value: parseInt(s, 10) } : { ok: false };
    if (field.kind === "float") {
      const v = Number(s);
      return Number.isFinite(v) ? { ok: true, value: v } : { ok: false };
    }
    return { ok: true, value: s };
  }

  const shown = (v) => (v === null || v === undefined ? "" : String(v));

  /** One labelled input bound to values[name], with a reset to defaults[name]. */
  function fieldInput(id, name, field, values, defaults) {
    const def = defaults[name];
    const wrap = h("div", { class: "jcb-field" });
    const reset = h("button", { type: "button", class: "jcb-reset", title: `Reset to ${shown(def) || "empty"}` }, "↺");
    const label = h("label", { for: id }, h("code", {}, name));
    let input;
    const changed = () => wrap.classList.toggle("jcb-changed", values[name] !== def);
    // The whitened spectral coefficients have their own prior section.
    const refresh = () => { changed(); if (name === "reparametrized") renderPrior(); update(); };

    if (field.kind === "bool") {
      input = h("input", { id, type: "checkbox", class: "jcb-switch" });
      input.checked = Boolean(values[name]);
      input.addEventListener("change", () => { values[name] = input.checked; refresh(); });
      reset.addEventListener("click", () => { values[name] = def; input.checked = Boolean(def); refresh(); });
    } else if (field.kind === "enum" || name === "crust_name") {
      const options = name === "crust_name" ? data.crusts : field.options;
      input = h("select", { id }, options.map((o) => h("option", { value: o }, o)));
      input.value = values[name];
      input.addEventListener("change", () => { values[name] = input.value; changed(); update(); });
      reset.addEventListener("click", () => { values[name] = def; input.value = def; changed(); update(); });
    } else {
      const numeric = field.kind === "int" || field.kind === "float";
      input = h("input", {
        id, type: "text", spellcheck: "false", autocomplete: "off",
        inputmode: numeric ? (field.kind === "int" ? "numeric" : "decimal") : null,
        placeholder: field.nullable ? "empty: not set" : shown(def),
      });
      input.value = shown(values[name]);
      input.addEventListener("input", () => {
        const r = parseInput(input.value, field);
        input.classList.toggle("jcb-invalid", !r.ok);
        if (r.ok) { values[name] = r.value; invalid.delete(id); } else { invalid.add(id); }
        changed();
        update();
      });
      reset.addEventListener("click", () => {
        values[name] = def; input.value = shown(def); input.classList.remove("jcb-invalid");
        invalid.delete(id); changed(); update();
      });
    }
    wrap.append(label, h("div", { class: "jcb-input" }, input, reset), h("div", { class: "jcb-hint" }, hintOf(name, field, id.split("-")[0]),
      HINT_DOCS[name] ? [" ", docLink(HINT_DOCS[name])] : null));
    changed();
    return wrap;
  }

  /** Main fields, then the other fields under "Advanced". */
  function fieldGrid(prefix, fields, values, defaults, main, hidden = []) {
    const split = core.splitFields(fields, main, hidden);
    const grid = h("div", { class: "jcb-grid" }, split.main.map((n) => fieldInput(`${prefix}-${n}`, n, fields[n], values, defaults)));
    if (split.advanced.length === 0) return grid;
    const adv = h("details", { class: "jcb-advanced" },
      h("summary", {}, `Advanced (${split.advanced.length})`),
      h("div", { class: "jcb-grid" }, split.advanced.map((n) => fieldInput(`${prefix}-${n}`, n, fields[n], values, defaults))));
    return h("div", {}, grid, adv);
  }

  /** Radio-like tiles to pick a type. */
  function typeTiles(name, info, current, onPick) {
    return h("div", { class: "jcb-tiles", role: "radiogroup" },
      Object.entries(info).map(([type, [title, text, path]]) => {
        const tile = h("div", {
          class: "jcb-tile" + (type === current ? " jcb-selected" : ""), role: "radio",
          tabindex: "0", "aria-checked": type === current ? "true" : "false",
          onclick: (e) => { if (e.target.tagName !== "A") onPick(type); },
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(type); } },
        },
        h("div", { class: "jcb-tile-head" }, h("span", { class: "jcb-dot" }), h("strong", {}, title)),
        h("p", {}, text), docLink(path));
        return tile;
      }));
  }

  function step(n, id, title, intro, ...content) {
    return h("section", { class: "jcb-step", id: `jcb-${id}` },
      h("div", { class: "jcb-step-head" }, h("span", { class: "jcb-badge" }, String(n)), h("h2", {}, title)),
      intro ? h("p", { class: "jcb-intro" }, intro) : null,
      h("div", { class: "jcb-step-body" }, ...content));
  }

  function replace(id, el) {
    const old = document.getElementById(id);
    if (old) {
      // The new inputs show the last valid values, so the errors of the old ones are gone.
      for (const input of old.querySelectorAll(".jcb-invalid")) invalid.delete(input.id);
      old.replaceWith(el);
    }
    return el;
  }

  // ------------------------------------------------------------------ sections
  function renderGeneral() {
    return replace("jcb-general", step(1, "general", "General options",
      "Seed, run mode and debugging. These sit at the top of config.yaml.",
      fieldGrid("general", data.general, state.general, DEFAULTS.general, core.MAIN_FIELDS.general)));
  }

  function pickEOS(type) {
    state.eos.type = type;
    // chiEFT is on by default, but fails without the break density of a CSE metamodel.
    const chieft = state.likelihoods.chieft;
    if (chieft.enabled && !core.likelihoodFitsEOS("chieft", type)) {
      chieft.enabled = false;
      toast(`Switched off chiEFT: it does not work with the ${EOS_INFO[type][0]} EOS`);
    }
    renderEOS(); renderLikelihoods(); renderPrior(); update();
  }

  function renderEOS() {
    const type = state.eos.type;
    return replace("jcb-eos", step(2, "eos", "Equation of state",
      "How the EOS is parametrized. Its parameters get their priors in step 7.",
      typeTiles("eos", EOS_INFO, type, pickEOS),
      h("h3", {}, `${EOS_INFO[type][0]} settings`),
      fieldGrid(`eos-${type}`, data.eos[type], state.eos.values[type], DEFAULTS.eos.values[type],
        core.MAIN_FIELDS.eos[type], core.HIDDEN_EOS_FIELDS[type] || [])));
  }

  function renderTOV() {
    const type = state.tov.type;
    return replace("jcb-tov", step(3, "tov", "TOV solver",
      "The structure equations that turn an EOS into masses, radii and tidal deformabilities.",
      typeTiles("tov", TOV_INFO, type, (t) => { state.tov.type = t; renderTOV(); renderPrior(); update(); }),
      h("h3", {}, `${TOV_INFO[type][0]} settings`),
      fieldGrid(`tov-${type}`, data.tov[type], state.tov.values[type], DEFAULTS.tov.values[type], core.MAIN_FIELDS.tov[type])));
  }

  /** A card with a switch; its body shows only while it is on. */
  function toggleCard({ id, title, subtitle, info, path, on, onToggle, body, disabled, badge }) {
    const input = h("input", { type: "checkbox", class: "jcb-switch", id, disabled: disabled || null });
    input.checked = on;
    input.addEventListener("change", () => onToggle(input.checked));
    return h("div", { class: "jcb-card" + (on ? " jcb-on" : "") + (disabled ? " jcb-disabled" : "") },
      h("div", { class: "jcb-card-head" },
        input,
        h("label", { for: id, class: "jcb-card-title" },
          h("strong", {}, title), subtitle ? h("span", { class: "jcb-sub" }, subtitle) : null),
        badge ? h("span", { class: "jcb-pill" }, badge) : null,
        path ? docLink(path) : null),
      on ? h("div", { class: "jcb-card-body" }, info ? h("p", { class: "jcb-info" }, info) : null, body) : null);
  }

  function likelihoodFields(type) {
    return fieldGrid(`lk-${type}`, data.likelihoods[type], state.likelihoods[type].values,
      DEFAULTS.likelihoods[type].values, core.MAIN_FIELDS.likelihoods[type]);
  }

  function simpleLikelihood(type, extra) {
    const [title, text, path] = LIKELIHOOD_INFO[type];
    const L = state.likelihoods[type];
    const eos = state.eos.type;
    const incompatible = !core.likelihoodFitsEOS(type, eos);
    return toggleCard({
      id: `lk-${type}-on`, title, subtitle: type, info: text, path,
      on: L.enabled, disabled: incompatible && !L.enabled,
      badge: incompatible ? "not for this EOS" : null,
      onToggle: (v) => { L.enabled = v; renderLikelihoods(); update(); },
      body: [extra ? extra() : null, likelihoodFields(type)],
    });
  }

  function numberCell(obj, key, kind, label) {
    const id = `cell-${Math.random().toString(36).slice(2)}`;
    const input = h("input", { id, type: "text", inputmode: kind === "str" ? null : "decimal", "aria-label": label, value: shown(obj[key]) });
    input.addEventListener("input", () => {
      if (kind === "str") { obj[key] = input.value; update(); return; }
      const r = parseInput(input.value, { kind });
      input.classList.toggle("jcb-invalid", !r.ok);
      if (r.ok) { obj[key] = r.value; invalid.delete(id); } else invalid.add(id);
      update();
    });
    return h("td", {}, input);
  }

  function rowTable(rows, columns, onRemove) {
    return h("table", { class: "jcb-table" },
      h("thead", {}, h("tr", {}, columns.map(([, label]) => h("th", {}, label)), h("th", {}))),
      h("tbody", {}, rows.map((row, i) => h("tr", {},
        columns.map(([key, label, kind]) => numberCell(row, key, kind, label)),
        h("td", {}, h("button", { type: "button", class: "jcb-icon-btn", title: "Remove", onclick: () => onRemove(i) }, "✕"))))));
  }

  function radioBody() {
    const L = state.likelihoods.radio;
    const known = core.KNOWN_RADIO_PULSARS.filter((k) => !L.pulsars.some((p) => p.name === k.name));
    return h("div", {},
      rowTable(L.pulsars, [["name", "Pulsar", "str"], ["mass_mean", "Mass [M☉]", "float"], ["mass_std", "1σ [M☉]", "float"]],
        (i) => { L.pulsars.splice(i, 1); renderLikelihoods(); update(); }),
      h("div", { class: "jcb-row-buttons" },
        known.map((k) => h("button", { type: "button", class: "jcb-btn-small", onclick: () => { L.pulsars.push({ ...k }); renderLikelihoods(); update(); } },
          `+ PSR ${k.name}`)),
        h("button", { type: "button", class: "jcb-btn-small", onclick: () => { L.pulsars.push({ name: "", mass_mean: 2.0, mass_std: 0.1 }); renderLikelihoods(); update(); } },
          "+ Other pulsar")));
  }

  function mockBody() {
    const L = state.likelihoods.mock_mr;
    return h("div", {},
      h("p", { class: "jcb-info" }, `These rows become ${core.MOCK_JSON}, which is written next to the configuration.`),
      rowTable(L.observations, [
        ["name", "Name", "str"], ["mean_mass", "M [M☉]", "float"], ["std_mass", "σ_M", "float"],
        ["mean_radius", "R [km]", "float"], ["std_radius", "σ_R", "float"], ["correlation", "ρ", "float"]],
      (i) => { L.observations.splice(i, 1); renderLikelihoods(); update(); }),
      h("div", { class: "jcb-row-buttons" },
        h("button", { type: "button", class: "jcb-btn-small", onclick: () => {
          L.observations.push({ name: `PSR${L.observations.length}`, mean_mass: 1.4, mean_radius: 12.0, std_mass: 0.1, std_radius: 0.1, correlation: 0.0 });
          renderLikelihoods(); update();
        } }, "+ Observation")));
  }

  function analysisSelect(key, pulsar, group) {
    const options = data.nicer_pulsars[key].analyses.filter((a) => a.group === group);
    if (options.length === 0) return h("span", { class: "jcb-muted" }, "No analysis available");
    const select = h("select", { "aria-label": `${group} analysis` },
      h("option", { value: "" }, "None"),
      options.map((a) => h("option", { value: a.author, title: `${a.model} model, ${a.data} data, arXiv:${a.arxiv}` },
        `${a.label} (R = ${a.radius[0]} km)`)));
    select.value = pulsar[group];
    select.addEventListener("change", () => { pulsar[group] = select.value; update(); });
    return select;
  }

  function gwFlowSelect(ev) {
    const select = h("select", { "aria-label": `${ev} flow` },
      data.gw_flows[ev].map((f) => h("option", { value: f.name, title: f.model_dir },
        f.default ? `${f.label} (default)` : f.label)));
    select.value = core.chosenGWFlow(state, data, ev).name;
    select.addEventListener("change", () => { state.likelihoods.gw.flows[ev] = select.value; update(); });
    return h("div", { class: "jcb-field" },
      h("label", {}, "Posterior samples behind the flow"), select,
      h("div", { class: "jcb-hint" }, "Every option is a normalizing flow that ships with jester. ",
        docLink("overview/likelihoods/gw.html", "Which flows are there?")));
  }

  function renderLikelihoods() {
    const L = state.likelihoods;
    const anyGW = Object.values(L.gw.events).some(Boolean);
    const anyNICER = Object.values(L.nicer.pulsars).some((p) => p.on);

    const gwCards = Object.keys(L.gw.events).map((ev) => toggleCard({
      id: `gw-${ev}`, title: ev, info: GW_EVENT_INFO[ev] || "", path: LIKELIHOOD_INFO.gw[2],
      on: L.gw.events[ev], onToggle: (v) => { L.gw.events[ev] = v; renderLikelihoods(); update(); },
      body: gwFlowSelect(ev),
    }));
    const nicerCards = Object.entries(L.nicer.pulsars).map(([key, p]) => toggleCard({
      id: `nicer-${key}`, title: `PSR ${data.nicer_pulsars[key].psr_name}`, info: NICER_INFO[key] || "",
      path: LIKELIHOOD_INFO.nicer[2], on: p.on,
      onToggle: (v) => { p.on = v; renderLikelihoods(); update(); },
      body: h("div", { class: "jcb-grid" },
        h("div", { class: "jcb-field" }, h("label", {}, "Amsterdam analysis"), analysisSelect(key, p, "amsterdam")),
        h("div", { class: "jcb-field" }, h("label", {}, "Maryland analysis"), analysisSelect(key, p, "maryland"))),
    }));

    const group = (title, intro, ...cards) =>
      h("div", { class: "jcb-group" }, h("h3", {}, title), intro ? h("p", { class: "jcb-muted" }, intro) : null, ...cards);
    const shared = (type, label) => h("div", { class: "jcb-shared" }, h("h4", {}, label), likelihoodFields(type));

    return replace("jcb-likelihoods", step(4, "likelihoods", "Likelihoods",
      "Switch on the data you want to analyse. Each card opens with the default settings; change them if you like. Docs links open in a new tab, so your work here stays put.",
      group("Physical constraints", null, ["constraints_eos", "constraints_tov", "constraints_esym", "constraints_gamma"].map((t) => simpleLikelihood(t))),
      group("Nuclear theory", null, simpleLikelihood("chieft")),
      group("Radio timing", null, simpleLikelihood("radio", radioBody)),
      group("NICER X-ray timing", LIKELIHOOD_INFO.nicer[1], ...nicerCards, anyNICER ? shared("nicer", "Settings shared by all NICER pulsars") : null),
      group("Gravitational waves", LIKELIHOOD_INFO.gw[1], ...gwCards, anyGW ? shared("gw", "Settings shared by all GW events") : null),
      group("Synthetic data and tests", null, simpleLikelihood("mock_mr", mockBody), simpleLikelihood("zero"))));
  }

  function renderSampler() {
    const type = state.sampler.type;
    return replace("jcb-sampler", step(5, "sampler", "Sampler",
      "How the posterior is explored.",
      typeTiles("sampler", SAMPLER_INFO, type, (t) => { state.sampler.type = t; renderSampler(); update(); }),
      h("p", { class: "jcb-muted jcb-aside" }, "Already have a set of EOS tables? ", docLink(SAMPLER_INFO_REWEIGHT, "EOS reweighting")),
      h("h3", {}, `${SAMPLER_INFO[type][0]} settings`),
      fieldGrid(`sampler-${type}`, data.samplers[type], state.sampler.values[type], DEFAULTS.sampler.values[type],
        core.MAIN_FIELDS.samplers[type])));
  }
  const SAMPLER_INFO_REWEIGHT = "overview/samplers/eos_reweighting.html";

  function renderPost() {
    return replace("jcb-post", step(6, "post", "Postprocessing",
      "Plots made after sampling. Choose png if you want to look at them inside Colab.",
      fieldGrid("post", data.postprocessing, state.postprocessing.values, DEFAULTS.postprocessing.values, core.MAIN_FIELDS.postprocessing)));
  }

  function priorRow(name) {
    const row = state.prior.rows[name];
    const def = core.PRIOR_DEFAULTS[name];
    const [symbol, unit, text] = core.PRIOR_INFO[name] || [name, "", ""];
    const tr = h("tr", {});
    const cell = (key) => {
      const id = `prior-${name}-${key}`;
      const input = h("input", { id, type: "text", inputmode: "decimal", value: shown(row[key]), "aria-label": `${name} ${key}` });
      input.addEventListener("input", () => {
        const r = parseInput(input.value, { kind: "float" });
        input.classList.toggle("jcb-invalid", !r.ok);
        if (r.ok) { row[key] = r.value; invalid.delete(id); } else invalid.add(id);
        changed(); update();
      });
      return input;
    };
    const dist = h("select", { "aria-label": `${name} distribution` },
      h("option", { value: "uniform" }, "Uniform"), h("option", { value: "fixed" }, "Fixed"));
    dist.value = row.dist;
    dist.addEventListener("change", () => { row.dist = dist.value; renderPrior(); update(); });
    const reset = h("button", { type: "button", class: "jcb-reset", title: "Reset to default", onclick: () => {
      state.prior.rows[name] = { ...def }; renderPrior(); update();
    } }, "↺");
    const changed = () => tr.classList.toggle("jcb-changed", JSON.stringify(row) !== JSON.stringify(def));
    tr.append(
      h("td", {}, h("code", {}, name), h("div", { class: "jcb-hint" }, text + (unit ? ` [${unit}]` : ""))),
      h("td", {}, dist),
      ...(row.dist === "fixed"
        ? [h("td", { colspan: "2" }, h("div", { class: "jcb-bounds" }, h("span", {}, "value"), cell("value")))]
        : [h("td", {}, cell("min")), h("td", {}, cell("max"))]),
      h("td", {}, reset));
    changed();
    return tr;
  }

  function renderPrior() {
    const groups = core.priorGroups(state);
    return replace("jcb-prior", step(7, "prior", "Prior",
      "The prior of every parameter of your EOS and TOV choice, with jester's default ranges. Pick Fixed to pin a parameter.",
      groups.map((g) => h("div", { class: "jcb-group" },
        h("h3", {}, g.title),
        g.reparametrized ? h("p", { class: "jcb-muted" }, "The four whitened coefficients get a unit multivariate Gaussian prior; widen it with sigma_scale in step 2.") : null,
        g.params.length ? h("table", { class: "jcb-table jcb-prior-table" },
          h("thead", {}, h("tr", {}, h("th", {}, "Parameter"), h("th", {}, "Distribution"), h("th", {}, "Lower"), h("th", {}, "Upper"), h("th", {}))),
          h("tbody", {}, g.params.map(priorRow))) : null,
        g.note ? h("p", { class: "jcb-muted" }, g.note) : null))));
  }

  // ------------------------------------------------------------------ output
  let activeTab = "config.yaml";
  const MISSING_REFERENCE_URL =
    "https://github.com/nuclear-multimessenger-astronomy/jester/issues/new?template=missing_reference.yml";

  /** Download every tab that is a file, so all but the notebook cell. */
  function downloadFiles() {
    for (const [name, text] of Object.entries(core.buildTabs(state, data))) {
      if (name !== core.CELL_TAB) download(name, text);
    }
  }

  function downloadActiveTab() {
    const name = activeTab === core.CELL_TAB ? "notebook_cell.py" : activeTab;
    download(name, core.buildTabs(state, data)[activeTab]);
  }

  function download(name, text, type = "text/plain") {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const a = h("a", { href: url, download: name });
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /** Copy text; resolves to whether it worked. */
  async function copyText(text) {
    // execCommand runs before the first await, so still inside the click and
    // before a new tab takes the focus. The async API is the fallback.
    const area = h("textarea", { style: "position:fixed;top:-1000px;opacity:0", readonly: true });
    area.value = text;
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    area.remove();
    if (ok) return true;
    if (!navigator.clipboard) return false;
    try { await navigator.clipboard.writeText(text); return true; } catch (e) { return false; }
  }

  function toast(message) {
    const el = h("div", { class: "jcb-toast", role: "status" }, message);
    document.body.appendChild(el);
    requestAnimationFrame(() => el.classList.add("jcb-show"));
    setTimeout(() => { el.classList.remove("jcb-show"); setTimeout(() => el.remove(), 400); }, 3500);
  }

  function renderOutput() {
    const root = h("section", { class: "jcb-step jcb-output", id: "jcb-output" },
      h("div", { class: "jcb-step-head" }, h("span", { class: "jcb-badge" }, "✓"), h("h2", {}, "Your files")),
      h("p", { class: "jcb-intro" }, "These files update as you edit. Run them on a free Colab GPU, or download them for your own machine or cluster."),
      h("div", { id: "jcb-warnings" }),
      h("div", { class: "jcb-cta" },
        h("button", { type: "button", class: "jcb-shiny", id: "jcb-colab", onclick: openColab },
          h("span", { class: "jcb-shiny-icon" }, "▶"), "Run it on Google Colab"),
        h("div", { class: "jcb-cta-side" },
          h("button", { type: "button", class: "jcb-btn", onclick: () => download("jester_run.ipynb", core.buildNotebook(state, data), "application/json") }, "Download notebook"),
          h("button", { type: "button", class: "jcb-btn", onclick: downloadFiles }, "Download files"))),
      h("ol", { class: "jcb-steps-colab" },
        h("li", {}, "The button copies a cell with your files (see \"Notebook cell\" below for its contents) and opens the jester Colab notebook in a new tab, where you can paste the contents of your config and prior files."),
        h("li", {}, "In Colab, pick the free T4 GPU (Runtime > Change runtime type)."),
        h("li", {}, "Replace the contents of cell 2, \"Your configuration\", with your clipboard, then choose Runtime > Run all.")),
      h("p", { class: "jcb-muted" }, "Prefer no copy and paste? Download the notebook and open it in Colab with File > Upload notebook: your configuration is already inside."),
      h("div", { class: "jcb-tabs", role: "tablist", id: "jcb-tabs" }),
      h("div", { class: "jcb-code" },
        h("div", { class: "jcb-code-actions" },
          h("button", { type: "button", class: "jcb-btn-small", onclick: copyActiveFile }, "Copy"),
          h("button", { type: "button", class: "jcb-btn-small", onclick: downloadActiveTab }, "Download")),
        h("pre", {}, h("code", { id: "jcb-code" }))),
      h("p", { class: "jcb-muted", id: "jcb-bib-note", hidden: true },
        "The papers to cite in work that uses this configuration, as BibTeX from INSPIRE-HEP. ",
        "The comment above each entry says why it is cited; lines marked JESTER NOTE point out data that jester has no reference for. ",
        "jester writes the same file for any config.yaml with ", h("code", {}, "jester_citations config.yaml"), ". ",
        "Note: we try our best to keep these references complete and up to date. ",
        "If you spot a reference with wrong information or think a reference is missing, please ",
        h("a", { href: MISSING_REFERENCE_URL, target: "_blank", rel: "noopener" }, "open an issue"), "."),
      h("p", { class: "jcb-muted", id: "jcb-cell-note", hidden: true },
        "The cell that \"Run it on Google Colab\" copies: it writes the files of your run. ",
        "Paste it over cell 2, \"Your configuration\", of the ",
        h("a", { href: core.COLAB_URL, target: "_blank", rel: "noopener" }, "jester Colab notebook"), "."),
      h("p", { class: "jcb-muted", id: "jcb-run-note" }, "Run it locally with ", h("code", {}, "run_jester_inference config.yaml"),
        " in the directory that holds the files. Unsure about a field? See the ", docLink("inference/yaml_reference.html", "YAML reference"), "."));
    return replace("jcb-output", root);
  }

  async function copyActiveFile() {
    const name = activeTab;
    const ok = await copyText(core.buildTabs(state, data)[name]);
    toast(ok ? `Copied ${name}` : `Could not copy ${name}: download it instead.`);
  }

  async function openColab() {
    const copied = copyText(core.buildSetupCell(state, data));
    // Open the tab before waiting, or the browser blocks it as a pop-up.
    window.open(core.COLAB_URL, "_blank", "noopener");
    toast(await copied ? "Copied! In Colab, paste it over cell 2, \"Your configuration\"." : "Could not copy: download the notebook instead.");
  }

  function update() {
    saveState();
    const files = core.buildTabs(state, data);
    if (!(activeTab in files)) activeTab = "config.yaml";

    const tabs = document.getElementById("jcb-tabs");
    tabs.replaceChildren(...Object.keys(files).map((name) => h("button", {
      type: "button", role: "tab", class: "jcb-tab" + (name === activeTab ? " jcb-active" : ""),
      "aria-selected": name === activeTab ? "true" : "false",
      onclick: () => { activeTab = name; update(); },
    }, name)));
    document.getElementById("jcb-code").textContent = files[activeTab];
    document.getElementById("jcb-bib-note").hidden = activeTab !== "references.bib";
    document.getElementById("jcb-cell-note").hidden = activeTab !== core.CELL_TAB;
    document.getElementById("jcb-run-note").hidden = activeTab !== "config.yaml";

    const warnings = core.validate(state, data);
    if (invalid.size) warnings.unshift("Some fields hold text that is not a valid number (marked in red). The files use their last valid value.");
    const box = document.getElementById("jcb-warnings");
    box.replaceChildren(...(warnings.length
      ? [h("div", { class: "jcb-warning" }, h("strong", {}, "Check these before running:"), h("ul", {}, warnings.map((w) => h("li", {}, w))))]
      : []));
    document.getElementById("jcb-colab").classList.toggle("jcb-dim", warnings.length > 0);

    // Colour the preset whose files the current state reproduces exactly.
    const preset = core.matchingPreset(state, data);
    for (const chip of document.querySelectorAll(".jcb-chip[data-preset]")) {
      const on = chip.dataset.preset === preset;
      chip.classList.toggle("jcb-chip-active", on);
      chip.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }

  // ------------------------------------------------------------------ boot
  function renderAll() {
    renderGeneral(); renderEOS(); renderTOV(); renderLikelihoods(); renderSampler(); renderPost(); renderPrior(); renderOutput();
    update();
  }

  function applyPreset(name) {
    state = core.applyPreset(data, name);
    invalid.clear();
    renderAll();
    toast(`Loaded "${core.PRESETS[name].label}"`);
  }

  function resetAll() {
    state = core.defaultState(data);
    invalid.clear();
    renderAll();
    toast("Back to the defaults");
  }

  function boot() {
    const app = document.getElementById("jcb-app");
    if (!app || !core || !data) return;
    app.replaceChildren(
      h("div", { class: "jcb-presets" },
        h("span", { class: "jcb-muted" }, "Presets:"),
        Object.entries(core.PRESETS).map(([name, p]) =>
          h("button", { type: "button", class: "jcb-chip", "data-preset": name, title: p.description, onclick: () => applyPreset(name) }, p.label)),
        h("button", { type: "button", class: "jcb-chip jcb-chip-reset", title: "Forget all edits", onclick: resetAll }, "Reset all")),
      ...["general", "eos", "tov", "likelihoods", "sampler", "post", "prior", "output"].map((id) => h("div", { id: `jcb-${id}` })));
    renderAll();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
