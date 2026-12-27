// The PinkScan model in the browser: the score and the Grad-CAM map of an image.
// The files come from export_model() in scripts/build_site.py. Images stay in this page.

let model;
export function loadModel() {
  model ??= (async () => {
    const [ort, head] = await Promise.all([
      import("/assets/vendor/ort.wasm.min.mjs"),
      fetch("/assets/model.json").then((response) => response.json()),
    ]);
    ort.env.wasm.wasmPaths = "/assets/vendor/";
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create("/assets/backbone.onnx");
    return { ort, session, head };
  })();
  model.catch(() => {
    model = undefined; // let the visitor try again
  });
  return model;
}

// Weights of a bilinear resize that averages when shrinking, as Pillow does it.
function resizeWeights(from, to) {
  const scale = from / to;
  const support = Math.max(scale, 1);
  return Array.from({ length: to }, (_, i) => {
    const centre = (i + 0.5) * scale;
    const start = Math.max(Math.trunc(centre - support + 0.5), 0);
    const end = Math.min(Math.trunc(centre + support + 0.5), from);
    const weights = [];
    for (let x = start; x < end; x++) {
      weights.push(Math.max(0, 1 - Math.abs((x + 0.5 - centre) / support)));
    }
    const total = weights.reduce((a, b) => a + b, 0);
    return { start, weights: weights.map((w) => w / total) };
  });
}

// Pillow resizes 8-bit images with 22-bit integer weights. Doing the same gives the model
// the pixels it was trained and tested on.
const UNIT = 2 ** 22;
const toByte = (sum) => Math.min(255, Math.max(0, Math.floor((sum + UNIT / 2) / UNIT)));

function resize(source, width, height, channels, stride, toWidth, toHeight, bytes) {
  const middle = new Float32Array(toWidth * height * channels);
  const out = new Float32Array(toWidth * toHeight * channels);
  const round = bytes ? toByte : (value) => value;
  const plan = (from, to) =>
    resizeWeights(from, to).map(({ start, weights }) => ({
      start,
      weights: bytes ? weights.map((w) => Math.floor(w * UNIT + 0.5)) : weights,
    }));
  const columns = plan(width, toWidth);
  const lines = plan(height, toHeight);
  for (let y = 0; y < height; y++) {
    columns.forEach(({ start, weights }, x) => {
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) {
          sum += weights[k] * source[(y * width + start + k) * stride + c];
        }
        middle[(y * toWidth + x) * channels + c] = round(sum);
      }
    });
  }
  lines.forEach(({ start, weights }, y) => {
    for (let x = 0; x < toWidth * channels; x++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) {
        sum += weights[k] * middle[(start + k) * toWidth * channels + x];
      }
      out[y * toWidth * channels + x] = round(sum);
    }
  });
  return out;
}

export function drawn(image, width = image.width, height = image.height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, width, height);
  return context;
}

/** Run the model on an image; `threshold` separates the two classes. */
export async function analyse(image, threshold) {
  const { ort, session, head } = await loadModel();
  const { width, height } = image;
  const pixels = drawn(image).getImageData(0, 0, width, height).data;
  const input = resize(pixels, width, height, 3, 4, head.size, head.size, true);
  const tensor = new ort.Tensor("float32", input, [1, head.size, head.size, 3]);
  const { features } = await session.run({ [session.inputNames[0]]: tensor });
  const [, rows, columns, channels] = features.dims;

  // Evidence for "malignant" in each cell; its mean plus the bias is the logit.
  const evidence = new Float32Array(rows * columns);
  for (let cell = 0; cell < evidence.length; cell++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += features.data[cell * channels + c] * head.weights[c];
    evidence[cell] = sum;
  }
  const logit = evidence.reduce((a, b) => a + b, 0) / evidence.length + head.bias;
  const score = 1 / (1 + Math.exp(-logit));
  const cam = (sign) => {
    const map = evidence.map((value) => Math.max(0, sign * value));
    const peak = Math.max(...map);
    return peak > 0 ? { map: map.map((value) => value / peak), rows, columns } : null;
  };
  return {
    score,
    label: score >= threshold ? "malignant" : "benign",
    cams: { malignant: cam(1), benign: cam(-1) },
    turbo: head.turbo,
    maxSide: head.maxOverlaySide,
  };
}

const PINK = [255, 45, 138];

/** The image with the map of one class over it, in rainbow or in pink. */
export function overlay(image, result, target, strength, colours = "rainbow") {
  const shrink = Math.min(1, result.maxSide / Math.max(image.width, image.height));
  const width = Math.round(image.width * shrink);
  const height = Math.round(image.height * shrink);
  const context = drawn(image, width, height);
  const cam = result.cams[target];
  if (!cam) return context.canvas;
  const heat = resize(cam.map, cam.columns, cam.rows, 1, 1, width, height, false);
  const picture = context.getImageData(0, 0, width, height);
  for (let i = 0; i < heat.length; i++) {
    const value = Math.min(1, Math.max(0, heat[i]));
    const colour = 3 * Math.min(255, Math.trunc(value * 256));
    for (let c = 0; c < 3; c++) {
      const base = picture.data[4 * i + c];
      picture.data[4 * i + c] =
        colours === "pink"
          ? // The scan stays readable through the pink, and squares that did not count stay gray.
            base + Math.min(1, 2 * strength * value) * (PINK[c] * Math.min(1, 0.45 + base / 255) - base)
          : base + strength * (result.turbo[colour + c] - base);
    }
  }
  context.putImageData(picture, 0, 0);
  return context.canvas;
}
