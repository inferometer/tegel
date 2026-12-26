// The share cards name the GPUs the shown model runs on, not every GPU of the PC (serve/web/topbar.js, modelGpus).
const assert = require("node:assert"), fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const src = fs.readFileSync(path.join(__dirname, "../web/topbar.js"), "utf8");
const part = src.slice(src.indexOf("const busKey"), src.indexOf("const gpuNames"));
const modelGpus = vm.runInNewContext(part + "; modelGpus");
const gpus = [{ index: 0, name: "RTX 3070", bus: "00000000:0A:00.0" }, { index: 1, name: "RTX 2070 SUPER", bus: "00000000:0B:00.0" }];
const names = state => Array.from(modelGpus({ hardware_static: { gpus }, ...state }, "m"), g => g.index).join();
assert.equal(names({ engine: { model: "m", gpus: "0000:0b:00.0" } }), "1");                               // the engine's own, by address
assert.equal(names({ engine: { model: "m", gpus: "0000:0a:00.0,0000:0b:00.0" } }), "0,1");
assert.equal(names({ engine: {}, models: [{ id: "m", basalt: { gpu_ids: [1] } }] }), "1");                 // not loaded: the config's
assert.equal(names({ engine: { model: "m" }, replicas: [{ gpu: 0 }, { gpu: 1 }] }), "0,1");
assert.equal(names({ engine: { model: "m" } }), "0,1");                                                  // nothing says which: all
console.log("ok");
