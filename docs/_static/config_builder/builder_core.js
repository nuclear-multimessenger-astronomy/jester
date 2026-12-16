/*
 * Core logic of the jester configuration builder: turns the builder state into
 * config.yaml, prior.prior, the optional mock observation JSON, and a Colab
 * notebook. It has no DOM code, so it runs both in the browser and in node
 * (for the tests). Field names, types and defaults come from builder_data.js,
 * which docs/config_builder/generate_builder_data.py writes from the Pydantic
 * schemas of jester.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.JesterBuilderCore = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const REPO = "nuclear-multimessenger-astronomy/jester";
  const BRANCH = "main";
  const NOTEBOOK_PATH = "docs/config_builder/jester_colab.ipynb";
  const COLAB_URL = `https://colab.research.google.com/github/${REPO}/blob/${BRANCH}/${NOTEBOOK_PATH}`;
  const BUILDER_URL =
    "https://nuclear-multimessenger-astronomy.github.io/jester/config_builder/index.html";
  const RUN_DIR = "/content/my_jester_run";
  const MOCK_JSON = "mock_observations.json";
  const CELL_TAB = "Notebook cell";

  // ------------------------------------------------------------------ layout
  // Fields shown in the main panel of each block, in this order. Every other
  // field of the schema (except the hidden ones) is an "advanced" field: it is
  // shown under "Advanced" and only written when it differs from its default.
  const MAIN_FIELDS = {
    general: ["seed", "dry_run", "validate_only", "debug_nans"],
    eos: {
      metamodel: ["crust_name", "ndat_metamodel", "nmax_nsat"],
      metamodel_cse: ["crust_name", "nb_CSE", "ndat_metamodel", "nmax_nsat"],
      metamodel_peak_cse: ["crust_name", "ndat_metamodel", "nmax_nsat"],
      spectral: ["crust_name", "n_points_high", "reparametrized"],
    },
    tov: {
      gr: ["min_nsat_TOV", "ndat_TOV", "nb_masses"],
      anisotropy: ["min_nsat_TOV", "ndat_TOV", "nb_masses"],
    },
    likelihoods: {
      constraints_eos: [],
      constraints_tov: [],
      constraints_esym: [],
      constraints_gamma: [],
      chieft: ["nb_n"],
      radio: [],
      nicer: ["N_masses_evaluation", "N_masses_batch_size", "seed"],
      gw: ["N_masses_evaluation", "N_masses_batch_size", "seed", "use_float32"],
      mock_mr: ["N_masses_evaluation", "N_masses_batch_size", "seed"],
      zero: [],
    },
    samplers: {
      "smc-rw": [
        "n_particles", "n_mcmc_steps", "target_ess", "random_walk_sigma",
        "adaptive_step_size", "n_eos_samples", "output_dir",
      ],
      "blackjax-ns-aw": [
        "n_live", "n_delete_frac", "n_target", "max_mcmc", "max_proposals",
        "termination_dlogz", "n_eos_samples", "output_dir",
      ],
    },
    postprocessing: [
      "enabled", "make_cornerplot", "make_massradius", "make_masslambda",
      "make_pressuredensity", "make_histograms", "make_cs2", "make_contours",
      "plot_format",
    ],
  };

  // Fields the builder writes itself (lists, file names) or never writes.
  const HIDDEN_FIELDS = new Set(["type", "enabled", "events", "pulsars", "json_file"]);
  const HIDDEN_EOS_FIELDS = { metamodel: ["nb_CSE"], spectral: ["nb_CSE"] };

  // Order in which likelihoods appear in config.yaml.
  const LIKELIHOOD_ORDER = [
    "constraints_eos", "constraints_tov", "constraints_esym", "constraints_gamma",
    "chieft", "radio", "nicer", "gw", "mock_mr", "zero",
  ];
  const METAMODEL_TYPES = ["metamodel", "metamodel_cse", "metamodel_peak_cse"];
  // The EOS types that some likelihoods are limited to. chiEFT integrates up to
  // nbreak, which only the CSE metamodels have.
  const LIKELIHOOD_EOS_TYPES = {
    constraints_esym: METAMODEL_TYPES,
    constraints_gamma: ["spectral"],
    chieft: ["metamodel_cse", "metamodel_peak_cse"],
  };
  const likelihoodFitsEOS = (type, eos) => !(type in LIKELIHOOD_EOS_TYPES) || LIKELIHOOD_EOS_TYPES[type].includes(eos);

  // Builder defaults that differ from the schema defaults. They are sized for
  // the free Colab GPU: fewer particles and fewer masses per GW evaluation
  // than the examples in examples/inference/smc_random_walk/, and PNG plots,
  // which the Colab notebook can show inline.
  const BUILDER_DEFAULTS = {
    likelihoods: {
      gw: { N_masses_evaluation: 200, N_masses_batch_size: 200 },
    },
    samplers: {
      "smc-rw": { n_particles: 2000, n_mcmc_steps: 10, random_walk_sigma: 0.05, n_eos_samples: 2000 },
      "blackjax-ns-aw": { n_eos_samples: 2000 },
    },
    postprocessing: { plot_format: "png" },
  };

  // ------------------------------------------------------------------ priors
  // Default prior of every parameter the builder knows. The NEP ranges follow
  // examples/inference/smc_random_walk/GW170817/prior.prior.
  const PRIOR_DEFAULTS = {
    E_sat: { dist: "uniform", min: -16.1, max: -15.9, value: -16.0 },
    K_sat: { dist: "uniform", min: 150.0, max: 300.0, value: 225.0 },
    Q_sat: { dist: "uniform", min: -500.0, max: 1100.0, value: 300.0 },
    Z_sat: { dist: "uniform", min: -2500.0, max: 1500.0, value: -500.0 },
    E_sym: { dist: "uniform", min: 28.0, max: 45.0, value: 32.0 },
    L_sym: { dist: "uniform", min: 10.0, max: 200.0, value: 60.0 },
    K_sym: { dist: "uniform", min: -300.0, max: 100.0, value: -100.0 },
    Q_sym: { dist: "uniform", min: -800.0, max: 800.0, value: 0.0 },
    Z_sym: { dist: "uniform", min: -2500.0, max: 1500.0, value: -500.0 },
    nbreak: { dist: "uniform", min: 0.16, max: 0.32, value: 0.24 },
    gaussian_peak: { dist: "uniform", min: 0.1, max: 1.0, value: 0.5 },
    gaussian_mu: { dist: "uniform", min: 0.32, max: 1.92, value: 1.0 },
    gaussian_sigma: { dist: "uniform", min: 0.016, max: 0.8, value: 0.2 },
    logit_growth_rate: { dist: "uniform", min: 0.1, max: 1.0, value: 0.5 },
    logit_midpoint: { dist: "uniform", min: 0.32, max: 5.6, value: 2.0 },
    gamma_0: { dist: "uniform", min: 0.2, max: 2.0, value: 1.0 },
    gamma_1: { dist: "uniform", min: -1.6, max: 1.7, value: 0.0 },
    gamma_2: { dist: "uniform", min: -0.6, max: 0.6, value: 0.0 },
    gamma_3: { dist: "uniform", min: -0.02, max: 0.02, value: 0.0 },
    lambda_BL: { dist: "fixed", min: -0.5, max: 0.5, value: 0.0 },
    lambda_DY: { dist: "uniform", min: -0.5, max: 0.5, value: 0.0 },
    lambda_HB: { dist: "fixed", min: 0.5, max: 1.5, value: 1.0 },
  };

  const PRIOR_INFO = {
    E_sat: ["E_{\\rm sat}", "MeV", "Binding energy at saturation"],
    K_sat: ["K_{\\rm sat}", "MeV", "Incompressibility"],
    Q_sat: ["Q_{\\rm sat}", "MeV", "Skewness"],
    Z_sat: ["Z_{\\rm sat}", "MeV", "Kurtosis"],
    E_sym: ["E_{\\rm sym}", "MeV", "Symmetry energy"],
    L_sym: ["L_{\\rm sym}", "MeV", "Slope of the symmetry energy"],
    K_sym: ["K_{\\rm sym}", "MeV", "Curvature of the symmetry energy"],
    Q_sym: ["Q_{\\rm sym}", "MeV", "Skewness of the symmetry energy"],
    Z_sym: ["Z_{\\rm sym}", "MeV", "Kurtosis of the symmetry energy"],
    nbreak: ["n_{\\rm break}", "fm⁻³", "Density where the metamodel stops"],
    gaussian_peak: ["c^2_{s,\\rm peak}", "", "Height of the sound-speed peak"],
    gaussian_mu: ["n_{\\rm peak}", "fm⁻³", "Density of the peak"],
    gaussian_sigma: ["\\sigma_{\\rm peak}", "fm⁻³", "Width of the peak"],
    logit_growth_rate: ["l_{\\rm sig}", "fm³", "Growth rate of the logistic part"],
    logit_midpoint: ["n_{\\rm sig}", "fm⁻³", "Midpoint of the logistic part"],
    gamma_0: ["\\gamma_0", "", "Spectral coefficient"],
    gamma_1: ["\\gamma_1", "", "Spectral coefficient"],
    gamma_2: ["\\gamma_2", "", "Spectral coefficient"],
    gamma_3: ["\\gamma_3", "", "Spectral coefficient"],
    lambda_BL: ["\\lambda_{\\rm BL}", "", "Bowers-Liang coupling (GR: 0)"],
    lambda_DY: ["\\lambda_{\\rm DY}", "", "Horvat et al. coupling (GR: 0)"],
    lambda_HB: ["\\lambda_{\\rm HB}", "", "Cosenza et al. coupling (GR: 1)"],
  };

  const NEPS = ["E_sat", "K_sat", "Q_sat", "Z_sat", "E_sym", "L_sym", "K_sym", "Q_sym", "Z_sym"];
  const PEAK_PARAMS = ["gaussian_peak", "gaussian_mu", "gaussian_sigma", "logit_growth_rate", "logit_midpoint"];
  const GAMMAS = ["gamma_0", "gamma_1", "gamma_2", "gamma_3"];
  const ANISOTROPY_PARAMS = ["lambda_BL", "lambda_DY", "lambda_HB"];

  /** Groups of prior parameters for the current EOS and TOV choice. */
  function priorGroups(state) {
    const groups = [];
    const eos = state.eos.type;
    if (METAMODEL_TYPES.includes(eos)) {
      groups.push({ title: "Nuclear empirical parameters", params: NEPS });
    }
    if (eos === "metamodel_cse") {
      groups.push({
        title: "Break density between the metamodel and the CSE [fm^-3]",
        params: ["nbreak"],
        note: "The 2 * nb_CSE + 1 CSE grid parameters (n_CSE_i_u, cs2_CSE_i) get uniform priors on [0, 1] automatically.",
      });
    }
    if (eos === "metamodel_peak_cse") {
      groups.push({ title: "Break density between the metamodel and the peakCSE [fm^-3]", params: ["nbreak"] });
      groups.push({ title: "peakCSE parameters (arXiv:2507.13039)", params: PEAK_PARAMS });
    }
    if (eos === "spectral") {
      if (state.eos.values.spectral.reparametrized) {
        groups.push({ title: "Whitened spectral coefficients (unit Gaussian)", params: [], reparametrized: true });
      } else {
        groups.push({ title: "Spectral expansion coefficients", params: GAMMAS });
      }
    }
    if (state.tov.type === "anisotropy") {
      groups.push({ title: "Anisotropy couplings (GR limit: 0, 0, 1)", params: ANISOTROPY_PARAMS });
    }
    return groups;
  }

  // ------------------------------------------------------------------ presets
  const KNOWN_RADIO_PULSARS = [
    { name: "J1614-2230", mass_mean: 1.937, mass_std: 0.014 },
    { name: "J0740+6620", mass_mean: 2.08, mass_std: 0.07 },
  ];

  // Both presets keep the reduced, Colab-sized settings of BUILDER_DEFAULTS:
  // 2000 particles, 10 MCMC steps and at most 200 masses per likelihood.
  const PRESETS = {
    gw170817_colab: {
      label: "GW170817",
      description: "GW170817 and the radio pulsars, sized for a free Colab GPU.",
      apply: (s) => {
        s.likelihoods.chieft.enabled = false;
        s.likelihoods.gw.events.GW170817 = true;
      },
    },
    multimessenger: {
      label: "Full multi-messenger",
      description: "chiEFT, radio, NICER and both GW events, at the same reduced settings.",
      apply: (s) => {
        for (const p of ["j0030", "j0437", "j0740"]) s.likelihoods.nicer.pulsars[p].on = true;
        s.likelihoods.gw.events.GW170817 = true;
        s.likelihoods.gw.events.GW190425 = true;
      },
    },
  };

  // ------------------------------------------------------------------ helpers
  const clone = (x) => JSON.parse(JSON.stringify(x));

  // Fields that hold structure rather than a value of their own. Note that
  // "enabled" is a real value in the postprocessing block.
  const STRUCTURAL_FIELDS = new Set(["type", "events", "pulsars", "json_file"]);

  function defaultsOf(fields) {
    const out = {};
    for (const [name, f] of Object.entries(fields)) {
      if (!STRUCTURAL_FIELDS.has(name) && f.kind !== "other") out[name] = f.default;
    }
    return out;
  }

  function yearOf(label) {
    const m = /(\d{4})/.exec(label);
    return m ? Number(m[1]) : 0;
  }

  function latestAnalysis(analyses, group) {
    const inGroup = analyses.filter((a) => a.group === group);
    if (inGroup.length === 0) return "";
    return inGroup.reduce((best, a) => (yearOf(a.label) > yearOf(best.label) ? a : best)).author;
  }

  // ------------------------------------------------------------------ state
  function defaultState(data) {
    const mapValues = (obj, fn) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, fn(v, k)]));
    const likelihoods = {};
    for (const type of LIKELIHOOD_ORDER) {
      const values = Object.assign(defaultsOf(data.likelihoods[type]), BUILDER_DEFAULTS.likelihoods[type] || {});
      likelihoods[type] = { enabled: false, values };
    }
    likelihoods.constraints_eos.enabled = true;
    likelihoods.chieft.enabled = true;
    likelihoods.radio.enabled = true;
    likelihoods.radio.pulsars = clone(KNOWN_RADIO_PULSARS);
    likelihoods.gw.events = Object.fromEntries(data.gw_events.map((e) => [e, false]));
    likelihoods.gw.flows = Object.fromEntries(data.gw_events.map((e) => [e, defaultGWFlow(data, e).name]));
    likelihoods.nicer.pulsars = mapValues(data.nicer_pulsars, (p) => ({
      on: false,
      amsterdam: latestAnalysis(p.analyses, "amsterdam"),
      maryland: latestAnalysis(p.analyses, "maryland"),
    }));
    likelihoods.mock_mr.observations = [
      { name: "PSR0", mean_mass: 1.4, mean_radius: 12.0, std_mass: 0.1, std_radius: 0.1, correlation: 0.1 },
    ];

    const samplerValues = mapValues(data.samplers, (fields, type) =>
      Object.assign(defaultsOf(fields), BUILDER_DEFAULTS.samplers[type] || {}));

    return {
      general: defaultsOf(data.general),
      eos: { type: "metamodel_cse", values: mapValues(data.eos, defaultsOf) },
      tov: { type: "gr", values: mapValues(data.tov, defaultsOf) },
      likelihoods,
      sampler: { type: "smc-rw", values: samplerValues },
      postprocessing: { values: Object.assign(defaultsOf(data.postprocessing), BUILDER_DEFAULTS.postprocessing) },
      prior: { rows: clone(PRIOR_DEFAULTS) },
    };
  }

  // ------------------------------------------------------------------ GW flows
  function defaultGWFlow(data, event) {
    return data.gw_flows[event].find((f) => f.default);
  }

  /** The flow chosen for a GW event; an unknown saved name falls back to the default. */
  function chosenGWFlow(state, data, event) {
    const name = (state.likelihoods.gw.flows || {})[event];
    return data.gw_flows[event].find((f) => f.name === name) || defaultGWFlow(data, event);
  }

  function applyPreset(data, name) {
    const state = defaultState(data);
    PRESETS[name].apply(state);
    return state;
  }

  /** Name of the preset whose files equal those of state, or null if none does. */
  function matchingPreset(state, data) {
    const files = JSON.stringify(buildFiles(state, data));
    for (const name of Object.keys(PRESETS)) {
      if (JSON.stringify(buildFiles(applyPreset(data, name), data)) === files) return name;
    }
    return null;
  }

  // ------------------------------------------------------------------ formatting
  const YAML_RESERVED = /^(true|false|yes|no|on|off|y|n|null|~)$/i;
  // Strings that may stay unquoted. They start with a letter, "_", "/", "./" or "../", because
  // YAML can read what starts with a digit, sign or dot as a number or date (2026-12-12, 0x10).
  const PLAIN_STRING = /^(?:[A-Za-z_]|\.{0,2}\/)[A-Za-z0-9_./+-]*$/;

  function formatFloat(v) {
    const abs = Math.abs(v);
    if (abs !== 0 && (abs >= 1e6 || abs < 1e-4)) {
      let [mantissa, exponent] = v.toExponential().split("e");
      if (!mantissa.includes(".")) mantissa += ".0";
      return `${mantissa}e${exponent}`;
    }
    return Number.isInteger(v) ? v.toFixed(1) : String(v);
  }

  function formatScalar(value, kind) {
    if (value === null || value === undefined) return "null";
    if (kind === "bool") return value ? "true" : "false";
    if (kind === "int") return String(Math.trunc(value));
    if (kind === "float") return formatFloat(value);
    const s = String(value);
    if (!PLAIN_STRING.test(s) || YAML_RESERVED.test(s)) return JSON.stringify(s);
    return s;
  }

  function valueKind(field) {
    return field.kind === "enum" ? "str" : field.kind;
  }

  /** Field names of a block, split into main and advanced. */
  function splitFields(fields, main, hidden = []) {
    const advanced = Object.keys(fields).filter(
      (n) => !HIDDEN_FIELDS.has(n) && !hidden.includes(n) && !main.includes(n) && fields[n].kind !== "other");
    return { main: main.filter((n) => n in fields), advanced };
  }

  function sameValue(a, b) {
    return a === b || (typeof a === "number" && typeof b === "number" && Math.abs(a - b) < 1e-12 * Math.max(1, Math.abs(b)));
  }

  /** YAML lines "name: value" for the main fields and the changed advanced fields. */
  function fieldLines(fields, values, main, hidden, indent) {
    const { main: mainNames, advanced } = splitFields(fields, main, hidden);
    const lines = [];
    const emit = (name) => {
      const v = values[name];
      if (v === null || v === undefined || v === "") {
        if (!fields[name].nullable) lines.push(`${indent}${name}: ${formatScalar(fields[name].default, valueKind(fields[name]))}`);
        return;
      }
      lines.push(`${indent}${name}: ${formatScalar(v, valueKind(fields[name]))}`);
    };
    mainNames.forEach(emit);
    advanced.filter((n) => !sameValue(values[n], fields[n].default)).forEach(emit);
    return lines;
  }

  // ------------------------------------------------------------------ outputs
  function enabledLikelihoods(state) {
    const L = state.likelihoods;
    return LIKELIHOOD_ORDER.filter((t) => {
      if (t === "gw") return Object.values(L.gw.events).some(Boolean);
      if (t === "nicer") return Object.values(L.nicer.pulsars).some((p) => p.on);
      return L[t].enabled;
    });
  }

  function likelihoodLines(type, state, data) {
    const L = state.likelihoods[type];
    const fields = data.likelihoods[type];
    const lines = [`- type: ${type}`, "  enabled: true"];
    if (type === "gw") {
      lines.push("  events:");
      for (const [name, on] of Object.entries(L.events)) {
        if (!on) continue;
        lines.push(`  - name: ${formatScalar(name, "str")}`);
        const flow = chosenGWFlow(state, data, name);
        if (!flow.default) lines.push(`    nf_model_dir: ${flow.model_dir}`);
      }
    } else if (type === "nicer") {
      lines.push("  pulsars:");
      for (const [key, p] of Object.entries(L.pulsars)) {
        if (!p.on) continue;
        lines.push(`  - name: ${key.toUpperCase()}`);
        if (p.amsterdam) lines.push(`    amsterdam_model_dir: jesterTOV/inference/flows/models/nicer/${key}/${p.amsterdam}`);
        if (p.maryland) lines.push(`    maryland_model_dir: jesterTOV/inference/flows/models/nicer/${key}/${p.maryland}`);
      }
    } else if (type === "radio") {
      lines.push("  pulsars:");
      for (const p of L.pulsars) {
        lines.push(`  - name: ${formatScalar(p.name, "str")}`);
        lines.push(`    mass_mean: ${formatFloat(p.mass_mean)}`);
        lines.push(`    mass_std: ${formatFloat(p.mass_std)}`);
      }
    } else if (type === "mock_mr") {
      lines.push(`  json_file: ${MOCK_JSON}`);
    }
    return lines.concat(fieldLines(fields, L.values, MAIN_FIELDS.likelihoods[type], [], "  "));
  }

  function buildConfigYaml(state, data) {
    const eosType = state.eos.type;
    const tovType = state.tov.type;
    const samplerType = state.sampler.type;
    const lines = [
      "# jester inference configuration, made with the configuration builder:",
      `# ${BUILDER_URL}`,
      ...fieldLines(data.general, state.general, MAIN_FIELDS.general, [], ""),
      "eos:",
      `  type: ${eosType}`,
      ...fieldLines(data.eos[eosType], state.eos.values[eosType], MAIN_FIELDS.eos[eosType], HIDDEN_EOS_FIELDS[eosType] || [], "  "),
      "tov:",
      `  type: ${tovType}`,
      ...fieldLines(data.tov[tovType], state.tov.values[tovType], MAIN_FIELDS.tov[tovType], [], "  "),
      "prior:",
      "  specification_file: prior.prior",
      "likelihoods:",
    ];
    for (const type of enabledLikelihoods(state)) lines.push(...likelihoodLines(type, state, data));
    lines.push(
      "sampler:",
      `  type: ${samplerType}`,
      ...fieldLines(data.samplers[samplerType], state.sampler.values[samplerType], MAIN_FIELDS.samplers[samplerType], [], "  "),
      "postprocessing:",
      ...fieldLines(data.postprocessing, state.postprocessing.values, MAIN_FIELDS.postprocessing, [], "  "),
    );
    return lines.join("\n") + "\n";
  }

  function priorLine(name, row) {
    if (row.dist === "fixed") return `${name} = Fixed(${formatFloat(row.value)}, parameter_names=["${name}"])`;
    return `${name} = UniformPrior(${formatFloat(row.min)}, ${formatFloat(row.max)}, parameter_names=["${name}"])`;
  }

  function buildPrior(state, data) {
    const lines = [
      "# jester prior, made with the configuration builder:",
      `# ${BUILDER_URL}`,
    ];
    for (const g of priorGroups(state)) {
      lines.push("", `# ${g.title}`);
      if (g.reparametrized) {
        lines.push(
          "# Centred on a fit to a radio-timing posterior and widened by sigma_scale (see the eos block).",
          `gamma_tilde = MultivariateGaussianPrior(parameter_names=[${GAMMAS.map((p) => `"${p}_tilde"`).join(", ")}])`);
      }
      for (const p of g.params) lines.push(priorLine(p, state.prior.rows[p]));
      if (g.note) lines.push(`# ${g.note}`);
    }
    return lines.join("\n") + "\n";
  }

  function buildMockJson(state) {
    if (!state.likelihoods.mock_mr.enabled) return null;
    return JSON.stringify(state.likelihoods.mock_mr.observations, null, 2) + "\n";
  }

  function buildFiles(state, data) {
    const files = { "config.yaml": buildConfigYaml(state, data), "prior.prior": buildPrior(state, data) };
    const mock = buildMockJson(state);
    if (mock !== null) files[MOCK_JSON] = mock;
    return files;
  }

  // ------------------------------------------------------------------ citations
  // Mirrors config_components in jesterTOV/inference/citations/match.py; the
  // registry, notes and BibTeX come from jester through builder_data.js.
  function crustComponent(name) {
    for (const family of ["GMRS", "MVCD"]) if (name.startsWith(`${family}_`)) return `crust:${family}`;
    return `crust:${name}`;
  }

  function citationComponents(state, data) {
    const C = data.citations;
    const known = (c) => c in C.components;
    const fill = (template, values) => template.replace(/\{(\w+)\}/g, (_, k) => values[k]);
    const components = ["jester"];
    const notes = [];

    const eos = state.eos.type;
    if (METAMODEL_TYPES.includes(eos)) components.push("eos:metamodel");
    if (eos !== "metamodel") components.push(`eos:${eos}`);
    const crustName = state.eos.values[eos].crust_name;
    if (known(crustComponent(crustName))) components.push(crustComponent(crustName));
    else notes.push(fill(C.notes.crust, { name: crustName }));

    if (state.tov.type !== "gr") components.push("tov:gr");
    components.push(`tov:${state.tov.type}`);

    const L = state.likelihoods;
    for (const type of enabledLikelihoods(state)) {
      components.push(`likelihood:${type}`);
      if (type === "chieft") {
        // match.py compares resolved files. A browser cannot, so only the path
        // relative to the repository root counts as the shipped band here.
        const isDefault = (which) => {
          const v = L.chieft.values[which];
          return v === null || v === undefined || v === "" ||
            String(v).replace(/^\.\//, "") === C.default_chieft_files[which];
        };
        if (isDefault("low_filename") && isDefault("high_filename")) components.push("chieft:default_band");
        else notes.push(C.notes.chieft);
      } else if (type === "radio") {
        for (const p of L.radio.pulsars) {
          const name = String(p.name).trim();
          if (!known(`radio:${name}`)) {
            notes.push(fill(C.notes.radio, { name }));
            continue;
          }
          const [mean, std] = C.radio_measurements[name];
          if (sameValue(p.mass_mean, mean) && sameValue(p.mass_std, std)) components.push(`radio:${name}`);
          else notes.push(fill(C.notes.radio_mass, { name }));
        }
      } else if (type === "nicer") {
        for (const [key, p] of Object.entries(L.nicer.pulsars)) {
          if (!p.on) continue;
          for (const author of [p.amsterdam, p.maryland]) {
            if (!author) continue;
            const component = `nicer:${key}/${author}`;
            if (known(component)) components.push(component);
            else notes.push(fill(C.notes.nicer, { path: `jesterTOV/inference/flows/models/nicer/${key}/${author}`, name: key.toUpperCase() }));
          }
        }
      } else if (type === "gw") {
        for (const [name, on] of Object.entries(L.gw.events)) {
          if (!on) continue;
          // Mirrors _gw_components in match.py: discovery papers, then the flow.
          const event = name.toUpperCase();
          if (known(`gw:${event}`)) components.push(`gw:${event}`);
          const flow = chosenGWFlow(state, data, name);
          if (known(`gw:${event}/${flow.name}`)) components.push(`gw:${event}/${flow.name}`);
          else notes.push(fill(C.notes.gw, { name }));
        }
      }
    }
    components.push(`sampler:${state.sampler.type}`);
    return { components, notes };
  }

  /** BibTeX of the papers the configuration should cite, as jester_citations writes it. */
  function buildCitations(state, data) {
    const C = data.citations;
    const { components, notes } = citationComponents(state, data);
    const entries = new Map();
    for (const component of components) {
      for (const [key, reason] of C.components[component] || []) {
        if (!entries.has(key)) entries.set(key, []);
        const reasons = entries.get(key);
        if (!reasons.includes(reason)) reasons.push(reason);
      }
    }
    const lines = [...C.header, ...notes.map((n) => `% JESTER NOTE: ${n}`)];
    for (const [key, reasons] of entries) {
      lines.push("", ...reasons.map((r) => `% JESTER CITATION: ${r}`), C.bibtex[key]);
    }
    return lines.join("\n") + "\n";
  }

  // ------------------------------------------------------------------ validation
  function validate(state, data) {
    const warnings = [];
    const enabled = enabledLikelihoods(state);
    const eos = state.eos.type;
    if (enabled.length === 0) warnings.push("Enable at least one likelihood: jester refuses a run without one.");
    if (enabled.includes("constraints_esym") && !likelihoodFitsEOS("constraints_esym", eos)) {
      warnings.push("constraints_esym only works with a metamodel EOS: disable it or pick a metamodel.");
    }
    if (enabled.includes("constraints_gamma") && !likelihoodFitsEOS("constraints_gamma", eos)) {
      warnings.push("constraints_gamma only works with the spectral EOS: disable it or pick the spectral EOS.");
    }
    if (enabled.includes("chieft") && !likelihoodFitsEOS("chieft", eos)) {
      warnings.push("chieft needs the break density of a CSE metamodel: disable it or pick Metamodel + CSE or Metamodel + peakCSE.");
    }
    for (const [key, p] of Object.entries(state.likelihoods.nicer.pulsars)) {
      if (p.on && !p.amsterdam && !p.maryland) {
        warnings.push(`NICER ${key.toUpperCase()}: choose an Amsterdam or a Maryland analysis (or both).`);
      }
    }
    if (enabled.includes("radio")) {
      if (state.likelihoods.radio.pulsars.length === 0) warnings.push("Radio timing: add at least one pulsar.");
      state.likelihoods.radio.pulsars.forEach((p, i) => {
        if (!p.name) warnings.push(`Radio timing: pulsar ${i + 1} needs a name.`);
        if (!(p.mass_std > 0)) warnings.push(`Radio timing: the mass uncertainty of ${p.name || `pulsar ${i + 1}`} must be positive.`);
      });
    }
    if (enabled.includes("mock_mr")) {
      const obs = state.likelihoods.mock_mr.observations;
      if (obs.length === 0) warnings.push("Mock mass-radius: add at least one observation.");
      obs.forEach((o, i) => {
        const name = o.name || `observation ${i + 1}`;
        if (!(o.std_mass > 0 && o.std_radius > 0)) warnings.push(`Mock mass-radius: ${name} needs positive uncertainties.`);
        if (!(Math.abs(o.correlation) < 1)) warnings.push(`Mock mass-radius: the correlation of ${name} must lie strictly between -1 and 1.`);
      });
    }
    let nSampled = 0;
    for (const g of priorGroups(state)) {
      if (g.reparametrized) nSampled += GAMMAS.length;
      for (const p of g.params) {
        const row = state.prior.rows[p];
        if (row.dist === "fixed") continue;
        nSampled += 1;
        if (!(row.min < row.max)) warnings.push(`Prior on ${p}: the lower bound must be below the upper bound.`);
      }
    }
    if (nSampled === 0 && eos !== "metamodel_cse") warnings.push("The prior fixes every parameter: leave at least one free.");
    return warnings;
  }

  // ------------------------------------------------------------------ Colab
  /** A Python literal for a string: a raw triple-quoted one when that is safe. */
  function pythonString(text) {
    if (text.includes("'''") || text.endsWith("\\")) return JSON.stringify(text);
    return `r'''${text}'''`;
  }

  function buildSetupCell(state, data) {
    const files = buildFiles(state, data);
    const entries = Object.entries(files).map(([name, text]) => `    "${name}": ${pythonString(text)},`);
    return [
      "# Your jester run, made with the configuration builder:",
      `# ${BUILDER_URL}`,
      "# To run another configuration, replace this whole cell with the one copied from the builder.",
      "import os",
      "",
      `RUN_DIR = "${RUN_DIR}"`,
      "FILES = {",
      ...entries,
      "}",
      "",
      "os.makedirs(RUN_DIR, exist_ok=True)",
      "for name, text in FILES.items():",
      "    with open(os.path.join(RUN_DIR, name), \"w\") as f:",
      "        f.write(text)",
      "os.chdir(RUN_DIR)",
      "print(f\"Wrote {', '.join(FILES)} to {RUN_DIR}\")",
    ].join("\n");
  }

  /**
   * The texts shown in the tabs of "Your files", by tab name: the files of the
   * run, the Colab cell that writes them, and the BibTeX of the papers to cite.
   * The last two stay out of buildFiles, so the cell carries only the run files.
   */
  function buildTabs(state, data) {
    const { "config.yaml": config, "prior.prior": prior, ...others } = buildFiles(state, data);
    return {
      "config.yaml": config,
      "prior.prior": prior,
      [CELL_TAB]: buildSetupCell(state, data),
      ...others,
      "references.bib": buildCitations(state, data),
    };
  }

  function toSource(text) {
    const lines = text.split("\n");
    return lines.map((l, i) => (i < lines.length - 1 ? l + "\n" : l)).filter((l) => l !== "");
  }

  function markdownCell(text) {
    return { cell_type: "markdown", metadata: {}, source: toSource(text) };
  }

  function codeCell(text) {
    return { cell_type: "code", execution_count: null, metadata: {}, outputs: [], source: toSource(text) };
  }

  function buildNotebook(state, data) {
    const cells = [
      markdownCell("# Run jester on a Google Colab GPU\n\n" +
        "This notebook installs [jester](https://github.com/nuclear-multimessenger-astronomy/jester), writes a configuration " +
        "and a prior file, and runs the inference on a free Colab GPU. Make your own configuration with the " +
        `[configuration builder](${BUILDER_URL}) and paste it into the configuration cell below.`),
      markdownCell("**Connect to a GPU first.** Open the menu next to \"Connect\" in the top right, click \"Change runtime type\" " +
        "and choose the T4 GPU, which Colab offers for free. Hovering over the \"RAM/Disk\" icon should then show " +
        "\"Connected to Python 3 Google Compute Engine backend (GPU)\".\n\n" +
        "Then run the cells from top to bottom (or use \"Runtime > Run all\")."),
      markdownCell("## 1. Install jester"),
      codeCell([
        "%cd /content",
        "!rm -rf jester/",
        "!git clone --depth 1 https://github.com/nuclear-multimessenger-astronomy/jester",
        "%cd /content/jester",
        "!which uv || pip install -q uv",
        "!uv venv --python=3.12",
        "!uv pip install --python .venv/bin/python -e \".[cuda12]\"",
      ].join("\n")),
      markdownCell("## 2. Your configuration\n\n" +
        "This cell writes the configuration and prior files of the run. If you came from the configuration builder, " +
        "click into the cell, select everything (Ctrl+A or Cmd+A) and paste (Ctrl+V or Cmd+V) the cell the builder copied for you."),
      codeCell(buildSetupCell(state, data)),
      codeCell("!cat config.yaml\n!echo\n!cat prior.prior"),
      markdownCell("## 3. Run the inference\n\n" +
        "Most of the first minutes go to compiling the likelihood. The log shows the progress of the sampler."),
      codeCell("!/content/jester/.venv/bin/run_jester_inference config.yaml"),
      markdownCell("## 4. Look at the results\n\n" +
        "The output directory holds the posterior in an HDF5 file and the plots. You can also browse it with the folder icon " +
        "in the left sidebar, and download files from there. Plots made with `plot_format: png` are shown below."),
      codeCell([
        "import glob",
        "import yaml",
        "from IPython.display import Image, display",
        "",
        "with open(os.path.join(RUN_DIR, \"config.yaml\")) as f:",
        "    sampler_config = yaml.safe_load(f)[\"sampler\"]",
        "OUTDIR = os.path.join(RUN_DIR, sampler_config.get(\"output_dir\", \"./outdir/\"))",
        "for path in sorted(glob.glob(os.path.join(OUTDIR, \"**\", \"*\"), recursive=True)):",
        "    print(path)",
        "for path in sorted(glob.glob(os.path.join(OUTDIR, \"**\", \"*.png\"), recursive=True)):",
        "    display(Image(filename=path))",
      ].join("\n")),
    ];
    const notebook = {
      cells,
      metadata: {
        accelerator: "GPU",
        colab: { gpuType: "T4", provenance: [] },
        kernelspec: { display_name: "Python 3", name: "python3" },
        language_info: { name: "python" },
      },
      nbformat: 4,
      nbformat_minor: 0,
    };
    return JSON.stringify(notebook, null, 1) + "\n";
  }

  return {
    COLAB_URL, BUILDER_URL, RUN_DIR, MOCK_JSON, CELL_TAB, REPO,
    MAIN_FIELDS, HIDDEN_EOS_FIELDS, LIKELIHOOD_ORDER, METAMODEL_TYPES, PRESETS, KNOWN_RADIO_PULSARS,
    PRIOR_DEFAULTS, PRIOR_INFO,
    defaultState, applyPreset, matchingPreset, defaultGWFlow, chosenGWFlow, priorGroups, splitFields, enabledLikelihoods, likelihoodFitsEOS,
    formatScalar, buildConfigYaml, buildPrior, buildMockJson, buildFiles,
    citationComponents, buildCitations,
    validate, pythonString, buildSetupCell, buildTabs, buildNotebook,
  };
});
