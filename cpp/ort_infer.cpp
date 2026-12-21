// Minimal ONNX Runtime C++ inference for defect-inspection models (kinds: efficientad, seg).
// Usage:
//   ort_infer MODEL.onnx INPUT KIND SIZE [--mode center_crop|letterbox] [--image-size N]
//             [--mean m0 m1 m2] [--std s0 s1 s2] [--threads N] [--out-map map.pgm]
// INPUT is either a P6 PPM image (preprocessed here: bilinear resize + crop/letterbox + normalise) or a raw
// float32 CHW tensor file (.bin) that was preprocessed elsewhere (exact parity check with Python).
// Note: the PPM path uses plain bilinear resize; Pillow's BILINEAR also low-pass filters when downscaling,
// so scores differ slightly from the Python service. Use .bin input to compare inference only.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Image { int w = 0, h = 0; std::vector<unsigned char> rgb; };

static Image read_ppm(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::string magic; int maxv = 0; Image im;
  f >> magic;
  if (magic != "P6") throw std::runtime_error("only binary PPM (P6) is supported");
  auto skip_comments = [&]() { while (f >> std::ws && f.peek() == '#') { std::string line; std::getline(f, line); } };
  skip_comments(); f >> im.w; skip_comments(); f >> im.h; skip_comments(); f >> maxv;
  if (maxv != 255 || im.w <= 0 || im.h <= 0 || im.w > 20000 || im.h > 20000) throw std::runtime_error("bad PPM header");
  f.get();
  im.rgb.resize(static_cast<size_t>(im.w) * im.h * 3);
  f.read(reinterpret_cast<char*>(im.rgb.data()), static_cast<std::streamsize>(im.rgb.size()));
  if (!f) throw std::runtime_error("truncated PPM");
  return im;
}

// Bilinear resize with half-pixel centres (same convention as torch align_corners=False).
static std::vector<float> resize(const Image& im, int ow, int oh) {
  std::vector<float> out(static_cast<size_t>(ow) * oh * 3);
  for (int y = 0; y < oh; ++y) {
    float sy = std::min(std::max((y + 0.5f) * im.h / oh - 0.5f, 0.f), im.h - 1.f);
    int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, im.h - 1); float wy = sy - y0;
    for (int x = 0; x < ow; ++x) {
      float sx = std::min(std::max((x + 0.5f) * im.w / ow - 0.5f, 0.f), im.w - 1.f);
      int x0 = static_cast<int>(sx), x1 = std::min(x0 + 1, im.w - 1); float wx = sx - x0;
      for (int c = 0; c < 3; ++c) {
        auto p = [&](int yy, int xx) { return static_cast<float>(im.rgb[(static_cast<size_t>(yy) * im.w + xx) * 3 + c]); };
        float top = p(y0, x0) * (1 - wx) + p(y0, x1) * wx, bot = p(y1, x0) * (1 - wx) + p(y1, x1) * wx;
        out[(static_cast<size_t>(y) * ow + x) * 3 + c] = top * (1 - wy) + bot * wy;
      }
    }
  }
  return out;
}

static std::vector<float> preprocess(const Image& im, int size, const std::string& mode, int image_size,
                                     const float mean[3], const float stdv[3]) {
  std::vector<float> chw(static_cast<size_t>(3) * size * size, 0.f);
  auto put = [&](int y, int x, const float* px) {
    for (int c = 0; c < 3; ++c) chw[(static_cast<size_t>(c) * size + y) * size + x] = (px[c] / 255.f - mean[c]) / stdv[c];
  };
  if (mode == "letterbox") {
    float s = static_cast<float>(size) / std::max(im.w, im.h);
    int cw = std::max(1, static_cast<int>(std::lround(im.w * s))), ch = std::max(1, static_cast<int>(std::lround(im.h * s)));
    int left = (size - cw) / 2, top = (size - ch) / 2;
    auto r = resize(im, cw, ch);
    const float zero[3] = {0, 0, 0};
    for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) put(y, x, zero);
    for (int y = 0; y < ch; ++y) for (int x = 0; x < cw; ++x) put(top + y, left + x, &r[(static_cast<size_t>(y) * cw + x) * 3]);
  } else {
    float s = static_cast<float>(image_size) / std::min(im.w, im.h);
    int rw = std::max(1, static_cast<int>(std::lround(im.w * s))), rh = std::max(1, static_cast<int>(std::lround(im.h * s)));
    auto r = resize(im, rw, rh);
    int left = std::max(0, (rw - size) / 2), top = std::max(0, (rh - size) / 2);
    for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) put(y, x, &r[(static_cast<size_t>(top + y) * rw + left + x) * 3]);
  }
  return chw;
}

int main(int argc, char** argv) {
  if (argc < 5) { std::cerr << "usage: ort_infer MODEL.onnx INPUT KIND SIZE [options]\n"; return 2; }
  std::string model = argv[1], input = argv[2], kind = argv[3], mode = "center_crop", out_map;
  int size = std::atoi(argv[4]), image_size = 0, threads = 1;
  float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
  for (int i = 5; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](int n) { if (i + n >= argc) throw std::runtime_error("missing value for " + a); };
    if (a == "--mode") { need(1); mode = argv[++i]; }
    else if (a == "--image-size") { need(1); image_size = std::atoi(argv[++i]); }
    else if (a == "--threads") { need(1); threads = std::atoi(argv[++i]); }
    else if (a == "--out-map") { need(1); out_map = argv[++i]; }
    else if (a == "--mean") { need(3); for (int c = 0; c < 3; ++c) mean[c] = static_cast<float>(std::atof(argv[++i])); }
    else if (a == "--std") { need(3); for (int c = 0; c < 3; ++c) stdv[c] = static_cast<float>(std::atof(argv[++i])); }
    else { std::cerr << "unknown option " << a << "\n"; return 2; }
  }
  if (image_size == 0) image_size = size;
  if (kind != "efficientad" && kind != "seg") { std::cerr << "KIND must be efficientad or seg\n"; return 2; }
  try {
    std::vector<float> x;
    if (input.size() > 4 && input.substr(input.size() - 4) == ".bin") {
      std::ifstream f(input, std::ios::binary);
      x.resize(static_cast<size_t>(3) * size * size);
      f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
      if (!f) throw std::runtime_error("raw tensor file has fewer than 3*SIZE*SIZE floats");
    } else {
      x = preprocess(read_ppm(input), size, mode, image_size, mean, stdv);
    }
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ort_infer");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(threads);
    Ort::Session session(env, model.c_str(), so);
    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name = session.GetInputNameAllocated(0, alloc);
    std::vector<std::string> out_names;
    for (size_t i = 0; i < session.GetOutputCount(); ++i) out_names.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
    std::vector<const char*> out_ptrs;
    for (auto& n : out_names) out_ptrs.push_back(n.c_str());
    std::array<int64_t, 4> shape{1, 3, size, size};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), shape.data(), shape.size());
    const char* in_ptr = in_name.get();
    auto outs = session.Run(Ort::RunOptions{nullptr}, &in_ptr, &tensor, 1, out_ptrs.data(), out_ptrs.size());
    const float* map = outs[0].GetTensorData<float>();
    size_t n = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    float score = (kind == "efficientad" && outs.size() > 1) ? outs[1].GetTensorData<float>()[0] : *std::max_element(map, map + n);
    std::printf("score %.6f\n", score);
    if (!out_map.empty()) {
      float lo = *std::min_element(map, map + n), hi = *std::max_element(map, map + n);
      std::ofstream f(out_map, std::ios::binary);
      f << "P5\n" << size << " " << size << "\n255\n";
      for (size_t i = 0; i < n; ++i) f.put(static_cast<char>(std::lround(255.f * (map[i] - lo) / (hi - lo + 1e-8f))));
    }
  } catch (const std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 1; }
  return 0;
}
