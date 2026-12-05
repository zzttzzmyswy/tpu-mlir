
module @ple_gather attributes {module.state = "TOP_F32", module.platform = "LLM", module.chip = "ALL", module.top_run_mode = "STATIC", module.weight_file = "ple_gather_weights.npz"} {
  func.func @main(%arg0: tensor<8xsi32>) -> tensor<8x128xf32> {
    %i = "top.Input"(%arg0) : (tensor<8xsi32>) -> tensor<8xsi32> loc("row")
    %w = "top.Weight"() : () -> tensor<1024x64xui8> loc("pairs")
    %s = "top.Weight"() : () -> tensor<1024x1xf32> loc("scales")
    %z = "top.Weight"() : () -> tensor<1024x1xui8> loc("zeros")
    %o = "top.A16Gather"(%w,%i,%s,%z) {axis = 0 : si32, keepdims = false, q_group_size = 128 : i64, weight_bits = 4 : i64} : (tensor<1024x64xui8>,tensor<8xsi32>,tensor<1024x1xf32>,tensor<1024x1xui8>) -> tensor<8x128xf32> loc("rows")
    return %o : tensor<8x128xf32>
  }
}
