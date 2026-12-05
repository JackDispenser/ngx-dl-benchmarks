module QuireLayers

using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, ProjectTo, ZeroTangent, @thunk,
    unthunk
using ConcreteStructs: @concrete
using Lux: Lux, BatchNorm, Chain, Conv, Dense, Dropout, LayerNorm, NoOpLayer, SamePad,
    WrappedFunction, ones32, randn32, zeros32
using LuxCore: LuxCore, AbstractLuxContainerLayer, AbstractLuxLayer, AbstractLuxWrapperLayer,
    StatefulLuxLayer
using NNlib: NNlib, DenseConvDims, PoolDims, gelu
using Random: AbstractRNG
using Static: StaticBool, False, True, dynamic, static
using UniversalNumbers: Posit, Quire, clear!, fma_product!, quire_bits

include("kernels.jl")
include("dense.jl")
include("conv.jl")
include("pooling.jl")
include("normalize.jl")
include("attention.jl")
include("embedding.jl")
include("containers.jl")
include("transformer.jl")

export QuireAdaptiveMeanPool, QuireBatchNorm, QuireClassTokens, QuireConv, QuireDense,
    QuireGlobalMeanPool, QuireLayerNorm, QuireMeanPool, QuireMultiHeadAttention,
    QuireSkipConnection, QuireViPosEmbedding, QuireVisionTransformerEncoder
export quire_add, quire_attention, quire_batchnorm, quire_conv, quire_layernorm, quire_matmul,
    quire_mean, quire_meanpool, quire_second_dim_mean

end
