---
title: "Autoencoders and VAEs"
summary: "An autoencoder compresses data through a bottleneck and rebuilds it; a variational autoencoder makes that bottleneck smooth enough to sample new data."
---

Many useful things are described by a short list of numbers: a face, a handwritten digit, a molecule. Finding that short description is hard when nobody labels the data. An **autoencoder** learns it without labels. It is trained to copy its own input, but the copy must pass through a narrow middle layer. The network cannot pass everything through, so it has to keep what matters and drop the rest.

The diagram shows the shape of the model. Follow the arrows from the input on the left to the loss on the right.

```mermaid
flowchart LR
  X["Input x (784 pixels)"] --> E["Encoder"]
  E --> Z["Bottleneck z (2 numbers)"]
  Z --> D["Decoder"]
  D --> XH["Reconstruction x-hat"]
  XH --> L["Loss: compare x-hat with x"]
  X --> L
```

## Encoder, bottleneck, decoder

The **encoder** is a network that maps the input $x$ to a code $z$ that is much smaller than $x$. The code is called the **latent vector**, and the narrow layer that holds it is the **bottleneck**. The **decoder** is a second network that maps $z$ back to an output $\hat{x}$ of the same size as $x$. Nothing about the task asks for a compact code, so the bottleneck is what creates one. If the bottleneck were as wide as the input, the network could learn to copy the input exactly and learn nothing useful.

The network is judged by the **reconstruction loss**, which measures how far $\hat{x}$ is from $x$. For real-valued data the usual choice is the mean squared error

$$
L_{rec} = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat{x}_i)^2
$$

where $n$ is the number of input values, $x_i$ is input value number $i$, and $\hat{x}_i$ is the matching output value. Training adjusts the encoder and decoder weights to make this number small.

## Why a plain autoencoder cannot generate

After training, the encoder places each training example at a point in the latent space. Those points cluster in some regions and leave large empty gaps elsewhere. The decoder has only ever seen codes near the training points, so it has no idea what to do in the gaps. Pick a random latent point between two digits and the decoder may return a blur or nonsense.

That is the **hole problem**. A plain autoencoder is good at compressing and reconstructing, but a random latent code is not guaranteed to decode to anything sensible. To use the latent space as a source of new data, we need it to be smooth and full.

## Variational autoencoders

A **variational autoencoder**, or VAE, was introduced in *Auto-Encoding Variational Bayes* by Kingma and Welling (2013). It changes the encoder so that it does not output one code per input. Instead, for each latent dimension, it outputs a mean $\mu$ and a **log-variance** $\log \sigma^2$. Working with the log keeps the variance positive without extra constraints. The code is then sampled from a normal distribution with that mean and spread.

Sampling directly would block learning, because a random draw is not a differentiable function of $\mu$ and $\sigma$. The **reparameterisation trick** fixes this by moving the randomness into a separate noise value $\varepsilon$, drawn from a standard normal distribution:

$$
z = \mu + \sigma \varepsilon, \qquad \sigma = \exp\!\left(\tfrac{1}{2}\log \sigma^2\right), \qquad \varepsilon \sim \mathcal{N}(0, 1)
$$

Here $\sigma$ is the standard deviation, $\varepsilon$ is the noise, and $z$ is the sampled code. Now the randomness is an input, and gradients can flow back through $\mu$ and $\sigma$ to the encoder.

The VAE loss adds a second term, the **KL divergence**. It measures how far each encoded distribution is from a standard normal distribution $\mathcal{N}(0, 1)$. Pulling every encoding toward the same standard normal is what fills the holes: nearby codes come from overlapping distributions, so the decoder learns to handle the whole region. For one latent dimension the KL term has a closed form:

$$
L_{KL} = \tfrac{1}{2}\left(\mu^2 + \sigma^2 - 1 - \log \sigma^2\right)
$$

The term is zero only when $\mu = 0$ and $\sigma = 1$, which is exactly the standard normal. The total loss is the reconstruction loss plus this KL term, summed over the latent dimensions.

## The worked example

Take one latent dimension with $\mu = 0.8$ and log-variance $\log \sigma^2 = -0.5$.

First find the standard deviation. Halve the log-variance to get $-0.25$, then take the exponential: $\sigma = e^{-0.25} \approx 0.7788$.

Next draw a sample with noise $\varepsilon = 0.3$. The sample is $z = 0.8 + 0.7788 \times 0.3 = 0.8 + 0.2336 = 1.0336$, which rounds to 1.034.

Now the KL term. The variance is $\sigma^2 = e^{-0.5} \approx 0.6065$, which is also what the log-variance gives back. Substitute into the formula:

$$
L_{KL} = \tfrac{1}{2}\,(0.64 + 0.6065 - 1 - (-0.5)) = \tfrac{1}{2}\,(0.7465) \approx 0.3733
$$

The value 0.64 is $\mu^2 = 0.8^2$. The encoding is not far from the standard normal, so the penalty is small but not zero. The Python block reproduces these numbers.

## Code

```python
import math

mu = 0.8
log_var = -0.5
eps = 0.3

sigma = math.exp(0.5 * log_var)                 # sigma = exp(log_var / 2)
z = mu + sigma * eps                            # reparameterisation trick
kl = 0.5 * (mu**2 + sigma**2 - 1 - log_var)     # closed-form KL, one dimension

print("sigma:", round(sigma, 4))                # 0.7788
print("z:", round(z, 3))                        # 1.034
print("KL:", round(kl, 3))                      # 0.373
print("z with eps = -1:", round(mu - sigma, 3)) # 0.021
```

## Where this shows up in LLMs

Latent diffusion image models, such as Stable Diffusion, use a VAE to compress an image into a much smaller latent grid. The generator works in that compact space, and the VAE decoder turns the result back into pixels. Language models do not use a VAE in this way, but the bottleneck idea appears in embedding models, which squeeze a passage into one vector that keeps its meaning.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does an autoencoder need a bottleneck narrower than its input?",
      "options": ["To force the network to keep only the most useful information", "To make training faster", "To add noise to the input", "To remove the need for a decoder"],
      "answer": 0,
      "explain": "A bottleneck narrower than the input stops the network from copying everything, so it must learn a compact description. Speed is a side effect, not the purpose, and the decoder is still needed to rebuild the input."
    },
    {
      "q": "Why does a VAE write the sample as z = mu + sigma x eps instead of drawing z directly from a normal distribution with mean mu?",
      "options": ["It makes the sample deterministic", "It removes the KL term from the loss", "It lets gradients flow through mu and sigma", "It forces the variance to zero"],
      "answer": 2,
      "explain": "The noise eps is an input that does not depend on the weights, so the path from the loss back to mu and sigma stays differentiable. A direct random draw cuts that path, which is the whole reason for the trick."
    },
    {
      "q": "A latent dimension has mu = 0 and log-variance = 0. What is its KL term?",
      "options": ["0.5", "0", "1", "-1"],
      "answer": 1,
      "explain": "With mu = 0 and log-variance = 0, sigma is 1, so the formula gives 0.5 (0 + 1 - 1 - 0) = 0. This encoding is already the standard normal. The tempting 0.5 forgets the minus 1 term."
    },
    {
      "q": "Using the worked example, mu = 0.8, log-variance = -0.5 and sigma = 0.7788, what sample z do you get if the noise is eps = -1?",
      "options": ["1.034", "-0.021", "0.8", "0.021"],
      "answer": 3,
      "explain": "z = 0.8 + 0.7788 x (-1) = 0.0212, which rounds to 0.021. The tempting 0.8 forgets to scale the noise by sigma, so it ignores the spread entirely."
    }
  ]
}
```
