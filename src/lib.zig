//! `zig-ocr` — High-performance pure-Zig OCR & HTR library, trainer, C ABI, and Bun FFI engine.
//! Stateless, thread-safe, zero runtime dependencies, supporting Kraken 7 `.safetensors`,
//! legacy CoreML `.mlmodel`, and Tesseract 4/5 `.traineddata` models.
const std = @import("std");
const build_options = @import("build_options");

pub const version = std.SemanticVersion.parse(build_options.version) catch unreachable;

pub const cpu = @import("cpu.zig");
pub const unicode = @import("unicode.zig");
pub const eval = @import("eval.zig");

pub const image = struct {
    pub const Image = @import("image/Image.zig");
    pub const GrayImage = Image.GrayImage;
    pub const RgbImage = Image.RgbImage;
    pub const png = @import("image/png.zig");
    pub const jpeg = @import("image/jpeg.zig");
    pub const tiff = @import("image/tiff.zig");
    pub const bmp_pnm = @import("image/bmp_pnm.zig");
    pub const detect = @import("image/detect.zig");
};

pub const preprocess = struct {
    pub const binarize = @import("preprocess/binarize.zig");
    pub const deskew = @import("preprocess/deskew.zig");
    pub const dewarp = @import("preprocess/dewarp.zig");
    pub const card_strip = @import("preprocess/card_strip.zig");
};

pub const segment = struct {
    pub const types = @import("segment/types.zig");
    pub const pageseg = @import("segment/pageseg.zig");
    pub const stamps = @import("segment/stamps.zig");
    pub const blla = @import("segment/blla.zig");
};

pub const tensor = struct {
    pub const Tensor = @import("tensor/Tensor.zig");
    pub const gemm = @import("tensor/gemm.zig");
    pub const ops = @import("tensor/ops.zig");
    pub const rnn = @import("tensor/rnn.zig");
};

pub const model = struct {
    pub const vgsl = @import("model/vgsl.zig");
    pub const codec = @import("model/codec.zig");
    pub const Network = @import("model/Network.zig");
    pub const safetensors = @import("model/safetensors.zig");
    pub const mlmodel = @import("model/mlmodel.zig");
    pub const traineddata = @import("model/traineddata.zig");
    pub const hub = @import("model/hub.zig");
};

pub const recognize = struct {
    pub const ctc = @import("recognize/ctc.zig");
    pub const postprocess = @import("recognize/postprocess.zig");
    pub const Recognizer = @import("recognize/Recognizer.zig");
};

pub const train = struct {
    pub const ctc_loss = @import("train/ctc_loss.zig");
    pub const optim = @import("train/optim.zig");
    pub const augment = @import("train/augment.zig");
    pub const Trainer = @import("train/Trainer.zig");
};

pub const formats = @import("export/formats.zig");

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(image);
    std.testing.refAllDecls(preprocess);
    std.testing.refAllDecls(segment);
    std.testing.refAllDecls(tensor);
    std.testing.refAllDecls(model);
    std.testing.refAllDecls(recognize);
    std.testing.refAllDecls(train);
}
