我要重构一下 @fusionmachine/core/graph.py , 现在其中的 op 还是从 torch 中直接迁移过来的, 是类似 call_module, call funtion 之类的,  现在想要构建为原生的 op, 但是同时保留部分 torch 的兼容接口.  我要求你首先在 model/ops 目录下构建一个 base 类, 为 op 定义提供基础. 随后为 torch的操作保留 兼容接口, 记录一个 call xxx ,同时记录 call 的 target. 然后提供几个原生的 op 接口, 原生接口要有 matmul, vector-add, vector-dot, silu , softmax, rmsnorm.

随后在 passes 中提供一个 general replace 的 pass (你想一下起一个什么名字合适), 这个 pass 提供一个注册功能, 将 torch 中的 op 调换为原生 op , 每个原生 op 类都去注册这个接口.

最后改写一下 @fusionmachine/passes/simplify.py 中的 pass, 识别一下新的 op 结构 

我已经有 ops 目录了, 你有关 op 的文件都放在 @fusionmachine/ops/ 目录下, 现在 ops 目录下的 fusionmatrix.py 要进行重构, 应用新的范式

