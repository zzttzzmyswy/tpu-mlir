
module @ple_portable attributes {module.FLOPs = 1024 : i64, module.addr_mode = "io_tag", module.asymmetric = false, module.chip = "cv84x6", module.cores = 1 : i64, module.devices = 1 : i64, module.high_precision = false, module.mode = "F32", module.platform = "LLM", module.q_group_size = 0 : i64, module.q_symmetric = false, module.state = "TPU_LOWERED", module.top_run_mode = "STATIC", module.weight_file = "ple_portable.npz"} {
  func.func @main(%arg0: tensor<8xsi32>) -> tensor<8x128xf32> {
    %none = "top.None"() : () -> none loc(unknown)
    %i = "top.Input"(%arg0) : (tensor<8xsi32>) -> tensor<8xsi32> loc("row")
    %w = "top.Weight"() : () -> tensor<1024x64xui8> loc("pairs")
    %s = "top.Weight"() : () -> tensor<1024x1xf16> loc("scales")
    %lut = "top.Weight"() : () -> tensor<256x2xf32> loc("nibbles")
    %packed = "tpu.Gather"(%w,%i,%none) {axis=0:si32,if_neg_index=false} : (tensor<1024x64xui8>,tensor<8xsi32>,none) -> tensor<8x64xui8> loc("packed_rows")
    %lookup = "tpu.Cast"(%packed) {with_scale=false} : (tensor<8x64xui8>) -> tensor<8x64xsi32> loc("index")
    %codes = "tpu.Gather"(%lut,%lookup,%none) {axis=0:si32,if_neg_index=false} : (tensor<256x2xf32>,tensor<8x64xsi32>,none) -> tensor<8x64x2xf32> loc("pairs_to_codes")
    %flat = "tpu.Reshape"(%codes) {shape=[8,128]} : (tensor<8x64x2xf32>) -> tensor<8x128xf32> loc("codes")
    %scale = "tpu.Gather"(%s,%i,%none) {axis=0:si32,if_neg_index=false} : (tensor<1024x1xf16>,tensor<8xsi32>,none) -> tensor<8x1xf16> loc("row_scales")
    %float = "tpu.Cast"(%scale) {with_scale=false} : (tensor<8x1xf16>) -> tensor<8x1xf32> loc("scale_f32")
    %out = "tpu.Mul"(%flat,%float) : (tensor<8x128xf32>,tensor<8x1xf32>) -> tensor<8x128xf32> loc("rows")
    return %out : tensor<8x128xf32>
  }
}
