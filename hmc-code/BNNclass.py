import jax.numpy as jnp
import jax.nn as jnn
import jax.scipy.special as jss
import numpyro
import numpyro.distributions as dist
import numpy as np

class BayesianNeuralNetwork:
    def __init__(self, N1, L, l0, l1, T, act):
        self.N1 = N1
        self.L = L
        self.l0 = l0
        self.l1 = l1
        self.T = T
        if act == 'tanh':
            self.act = jnp.tanh
        elif act == 'relu':
            self.act = jnn.relu
        elif act == 'linear':
            self.act = lambda x: x
        elif act == 'erf':
            self.act = jss.erf
        
    def model(self, X, y):

        self.P = X.shape[0]
        self.N0 = X.shape[1]

        # WEIGHT PRIORS
        weights = []
        weights.append(numpyro.sample("w1", dist.Normal(0., jnp.sqrt(1/self.l0)).expand([self.N0, self.N1])))
        for i in range(1, self.L):
            weights.append(numpyro.sample(f"w{i+1}", dist.Normal(0, jnp.sqrt(1/self.l1)).expand([self.N1, self.N1])))
        weights.append(numpyro.sample(f"w_out", dist.Normal(0, jnp.sqrt(1/self.l1)).expand([self.N1, 1])))
        
        # FORWARD PASS
        z = jnp.dot(X, weights[0]) / jnp.sqrt(self.N0)
        z = self.act(z)
        for i in range(1, self.L):
            z = jnp.dot(z, weights[i]) / jnp.sqrt(self.N1)
            z = self.act(z)
        y_pred = jnp.dot(z, weights[-1]).reshape(-1) / jnp.sqrt(self.N1)

        # LIKELIHOOD
        numpyro.sample("obs", dist.Normal(y_pred, jnp.sqrt(self.T)), obs=y)
    
    def forward(self, params, X):
        
        z = jnp.dot(X, params[f"w{1}"]) / jnp.sqrt(self.N0)
        z = self.act(z)
        for i in range(1, self.L):
            z = jnp.dot(z, params[f"w{i+1}"]) / jnp.sqrt(self.N1)
            z = self.act(z)
        y_pred = jnp.dot(z, params["w_out"]).reshape(-1) / jnp.sqrt(self.N1)

        return y_pred
    
def computeMse(model, samples, X_test, y_test, step):
    num_samples = len(samples['w1'])
    numMeasures = num_samples // step
    
    mse_list = []
    
    for i in range(numMeasures):
        params = {}
        for key in samples.keys():
            if key.startswith('w'):
                params[key] = samples[key][i * step]
        
        y_pred = model.forward(params, X_test)
        mse = jnp.mean((y_pred - y_test) ** 2)
        mse_list.append(mse)

    return jnp.array(mse_list)

def computeWeightsNorm(samples, L, step):
    num_samples = len(samples['w1'])
    numMeasures = num_samples // step
    
    weightsNorm_list = []
    
    for i in range(numMeasures):
        current_sample = i * step
        norms = jnp.zeros(L + 1)
        for j in range(L):
            norms = norms.at[j].set( jnp.sum( samples[f'w{j+1}'][current_sample] ** 2 ) )
        norms = norms.at[L].set( jnp.sum( samples['w_out'][current_sample] ** 2 ) )
        weightsNorm_list.append(norms)

    return jnp.array(weightsNorm_list)

def computeWeightsOverlap(samples1, samples2, L, step):
    num_samples = min(len(samples1['w1']), len(samples2['w1']))
    numMeasures = num_samples // step

    weightsOverlap_list = []

    for i in range(numMeasures):
        current_sample = i * step
        overlaps = jnp.zeros(L + 1)
        for j in range(L + 1):
            key = f'w{j+1}' if j < L else 'w_out'
            w1 = samples1[key][current_sample]
            w2 = samples2[key][current_sample]
            overlap = jnp.sum( w1 * w2 ) / jnp.sqrt( jnp.sum( w1 ** 2 ) * jnp.sum( w2 ** 2 ) )
            overlaps = overlaps.at[j].set( overlap )
        weightsOverlap_list.append(overlaps)

    return jnp.array(weightsOverlap_list)

def computeWeightsOverlapWithReference(samples, reference, L, step):
    num_samples = len(samples['w1'])
    numMeasures = num_samples // step

    weightsOverlap_list = []

    for i in range(numMeasures):
        current_sample = i * step
        overlaps = jnp.zeros(L + 1)
        for j in range(L + 1):
            key = f'w{j+1}' if j < L else 'w_out'
            w1 = samples[key][current_sample]
            w2 = reference[key]
            overlap = jnp.sum( w1 * w2 ) / jnp.sqrt( jnp.sum( w1 ** 2 ) * jnp.sum( w2 ** 2 ) )
            overlaps = overlaps.at[j].set( overlap )
        weightsOverlap_list.append(overlaps)

    return jnp.array(weightsOverlap_list)
