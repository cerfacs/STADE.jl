# fm_loss(loss, x0, x1, tt, freq, w1, b1, w2, b2, w3, b3, w4, b4, scale, feat, h1, h2, h3, n_h, nb, n_f)
#
# Flow-matching loss of a velocity network for 2D data. A point on the straight path between noise and data is x_t = (1-t)*x0 + t*x1.
# The network reads x_t and the Fourier features of t, has three hidden layers (SiLU, SiLU, tanh) and a linear output of 2 numbers.
# loss[1] receives the sum over the batch of scale * |v(x_t, t) - (x1 - x0)|^2. The caller sets loss[1] to zero before the call.
#
# loss: length-1 output array; loss[1] is increased by the loss of the batch
# x0: noise samples, length 2*nb, sample i at positions 2*i-1 and 2*i
# x1: data samples, same layout as x0
# tt: time of each sample, length nb
# freq: frequencies of the time features, length n_f
# w1: first layer weights, length n_h*(2 + 2*n_f), row j holds the weights of neuron j
# b1: first layer biases, length n_h
# w2, w3: hidden layer weights, length n_h*n_h, row j holds the weights of neuron j
# b2, b3: hidden layer biases, length n_h
# w4: output weights, length 2*n_h, row c holds the weights of output c
# b4: output biases, length 2
# scale: weight of each squared error, for example 1/(2*nb) for the mean
# feat: scratch array for the network input, length nb*(2 + 2*n_f)
# h1, h2, h3: scratch arrays for the hidden layers, length nb*n_h
# n_h: width of the hidden layers
# nb: number of samples in the batch
# n_f: number of time frequencies
function fm_loss(loss, x0, x1, tt, freq, w1, b1, w2, b2, w3, b3, w4, b4, scale, feat, h1, h2, h3, n_h, nb, n_f)
    d_in = 2 + 2 * n_f
    # position on the path, fused over samples and the 2 coordinates
    for idx = 1:nb * 2
        i = div(idx - 1, 2) + 1
        c = mod(idx - 1, 2) + 1
        feat[(i - 1) * d_in + c] = (1.0 - tt[i]) * x0[idx] + tt[i] * x1[idx]
    end
    # Fourier features of the time, fused over samples and frequencies
    for idx = 1:nb * n_f
        i = div(idx - 1, n_f) + 1
        q = mod(idx - 1, n_f) + 1
        feat[(i - 1) * d_in + 2 + q] = sin(freq[q] * tt[i])
        feat[(i - 1) * d_in + 2 + n_f + q] = cos(freq[q] * tt[i])
    end
    # first hidden layer (SiLU), fused over samples and neurons
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b1[j]
        for k = 1:d_in
            s += w1[(j - 1) * d_in + k] * feat[(i - 1) * d_in + k]
        end
        h1[idx] = s / (1.0 + exp(-s))
    end
    # second hidden layer (SiLU)
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b2[j]
        for k = 1:n_h
            s += w2[(j - 1) * n_h + k] * h1[(i - 1) * n_h + k]
        end
        h2[idx] = s / (1.0 + exp(-s))
    end
    # third hidden layer (tanh)
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b3[j]
        for k = 1:n_h
            s += w3[(j - 1) * n_h + k] * h2[(i - 1) * n_h + k]
        end
        h3[idx] = tanh(s)
    end
    # linear output and squared error against the target velocity x1 - x0
    for idx = 1:nb * 2
        i = div(idx - 1, 2) + 1
        c = mod(idx - 1, 2) + 1
        v = b4[c]
        for k = 1:n_h
            v += w4[(c - 1) * n_h + k] * h3[(i - 1) * n_h + k]
        end
        r = v - (x1[idx] - x0[idx])
        loss[1] = loss[1] + scale * r * r
    end
    return nothing
end
