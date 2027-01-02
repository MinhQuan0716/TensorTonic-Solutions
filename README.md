# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# Minh Quân Trần Trịnh's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/trantrinhminhquan.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Estimate a Scalar Derivative](https://www.tensortonic.com/problems/autograd-l01-finite-difference-derivative?utm_source=github&utm_medium=community&utm_campaign=solutions) | Estimate a scalar polynomial derivative with a forward finite difference using coefficients ordered by ascending power. |
| [Check a Product-Chain Gradient](https://www.tensortonic.com/problems/autograd-l01-gradient-check-product-chain?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compare analytic gradients with forward-difference estimates for a two-operation scalar graph. |
| [Apply a Gradient-Descent Step](https://www.tensortonic.com/problems/autograd-l01-gradient-descent-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply one NumPy gradient-descent update and compute the first-order predicted objective change without mutating inputs. |
| [Measure Scalar Expression Partials](https://www.tensortonic.com/problems/autograd-l01-scalar-expression-partials?utm_source=github&utm_medium=community&utm_campaign=solutions) | Estimate the three partial derivatives of a scalar expression by perturbing one input at a time. |
| [Build a Scalar Expression Graph](https://www.tensortonic.com/problems/autograd-l02-build-expression-graph?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a scalar expression graph in forward order from leaf records and addition or multiplication operations. |
| [Trace a Reachable Expression Graph](https://www.tensortonic.com/problems/autograd-l02-trace-reachable-graph?utm_source=github&utm_medium=community&utm_campaign=solutions) | Trace the ordered nodes and parent-to-child edges that contribute to one output in a scalar computation graph. |
| [Create an Addition Value Node](https://www.tensortonic.com/problems/autograd-l02-value-addition-node?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create a scalar addition node that stores its forward value, operation type, and ordered parent identifiers. |
| [Create a Multiplication Value Node](https://www.tensortonic.com/problems/autograd-l02-value-multiplication-node?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create a scalar multiplication node that stores its forward value, operation type, and ordered parent identifiers. |
| [Backpropagate Through a Scalar Neuron](https://www.tensortonic.com/problems/autograd-l04-neuron-backward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Evaluate one tanh neuron and manually propagate an upstream gradient to its inputs, weights, and bias. |
| [Evaluate a Scalar Neuron](https://www.tensortonic.com/problems/autograd-l04-neuron-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Evaluate a scalar PyTorch tanh neuron from aligned inputs, weights, and bias using promoted floating-point types. |
| [Gradient-Check a Scalar Neuron](https://www.tensortonic.com/problems/autograd-l04-neuron-gradient-check?utm_source=github&utm_medium=community&utm_campaign=solutions) | Check a tanh neuron's analytic parameter gradients against one-parameter-at-a-time forward differences in float64. |
| [Differentiate a Tanh Activation](https://www.tensortonic.com/problems/autograd-l04-tanh-forward-backward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Evaluate scalar tanh and manually combine its local derivative with an upstream gradient. |
| [Parameter-Matched SwiGLU Block](https://www.tensortonic.com/problems/cs336-l03-parameter-matched-swiglu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Choose a parameter-matched SwiGLU hidden width under an available-width limit, then evaluate the bias-free block. |
| [ELU Activation](https://www.tensortonic.com/problems/elu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ELU activation element-wise, retaining positive inputs and exponentially transforming negative values. |
| [Implement GELU Activation (Gaussian Error Linear Unit)](https://www.tensortonic.com/problems/gelu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the exact Gaussian Error Linear Unit activation element-wise with the erf function, with the formula and tests in the browser. |
| [Implement Leaky ReLU (with α)](https://www.tensortonic.com/problems/leaky-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply Leaky ReLU element-wise with a configurable negative slope while retaining positive inputs. |
| [Matrix Transpose](https://www.tensortonic.com/problems/matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in NumPy without built-in transpose helpers, preserving rectangular shapes and the original input. |
| [Implement ReLU Activation](https://www.tensortonic.com/problems/relu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ReLU activation element-wise by replacing negative values with zero and preserving nonnegative inputs. |
| [Implement Sigmoid in NumPy](https://www.tensortonic.com/problems/sigmoid-numpy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. |
| [BatchNorm in ResNet](https://www.tensortonic.com/research/resnet/resnet-batch-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement ResNet batch normalization with channel statistics, learned scale and bias, and training or inference behavior. |
| [Bottleneck Block](https://www.tensortonic.com/research/resnet/resnet-bottleneck?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a ResNet bottleneck block using 1x1 channel reduction, 3x3 convolution, and 1x1 channel expansion. |
| [Convolutional Block](https://www.tensortonic.com/research/resnet/resnet-conv-block?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a ResNet convolutional block with a projected shortcut that matches changed spatial and channel dimensions. |
| [Full ResNet Assembly](https://www.tensortonic.com/research/resnet/resnet-full-network?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a ResNet forward pass from the stem, residual stages, global average pooling, and the classification head. |
| [Identity Block](https://www.tensortonic.com/research/resnet/resnet-identity-block?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a ResNet identity block with a three-layer bottleneck branch, batch normalization, ReLU, and an unchanged skip path. |
| [Skip Connection Analysis](https://www.tensortonic.com/research/resnet/resnet-skip-connection?utm_source=github&utm_medium=community&utm_campaign=solutions) | Analyze ResNet skip connections by combining residual and identity tensors and tracking gradient flow through the addition. |
| [Class Token \[CLS\]](https://www.tensortonic.com/research/vit/vit-class-token?utm_source=github&utm_medium=community&utm_campaign=solutions) | Prepend a learned classification token to each Vision Transformer patch sequence for image-level prediction. |
| [ViT Encoder Block](https://www.tensortonic.com/research/vit/vit-encoder-block?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a Vision Transformer encoder block with layer normalization, multi-head attention, MLP, and residual connections. |
| [Complete Vision Transformer](https://www.tensortonic.com/research/vit/vit-full-network?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a complete Vision Transformer from patch embedding, class and position tokens, encoder blocks, and classifier. |
| [Classification Head](https://www.tensortonic.com/research/vit/vit-mlp-head?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the Vision Transformer classification head by normalizing and projecting the final class-token representation. |
| [Patch Embedding](https://www.tensortonic.com/research/vit/vit-patch-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Vision Transformer patch embeddings by splitting images into fixed patches and linearly projecting each patch. |
| [Position Embedding](https://www.tensortonic.com/research/vit/vit-position-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Add learned positional embeddings to Vision Transformer patch-token sequences while preserving batch dimensions. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/trantrinhminhquan?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->
