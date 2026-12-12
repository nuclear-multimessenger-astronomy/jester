// Write docs/config_builder/jester_colab.ipynb, the notebook that the
// configuration builder opens in Google Colab. Its configuration cell holds the
// "GW170817 on a free Colab GPU" preset, so the notebook also runs on its own.
//
// Usage, from the repository root:
//   uv run python docs/config_builder/generate_builder_data.py
//   node docs/config_builder/make_colab_notebook.cjs
const fs = require("node:fs");
const path = require("node:path");

const staticDir = path.join(__dirname, "..", "_static", "config_builder");
const data = require(path.join(staticDir, "builder_data.js"));
const core = require(path.join(staticDir, "builder_core.js"));

const out = path.join(__dirname, "jester_colab.ipynb");
fs.writeFileSync(out, core.buildNotebook(core.applyPreset(data, "gw170817_colab"), data));
console.log(`Wrote ${out}`);
