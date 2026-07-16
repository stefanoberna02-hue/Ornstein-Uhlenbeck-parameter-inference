function X = euler_maruyama(drift, diffusion, X0, h, dW)
%EULER_MARUYAMA Simulate a scalar Ito SDE with a fixed time step.
%
%   X = EULER_MARUYAMA(DRIFT, DIFFUSION, X0, H, DW) approximates
%
%       dX(t) = drift(t, X(t)) dt + diffusion(t, X(t)) dW(t),
%       X(0)  = X0,
%
%   using the Euler-Maruyama update
%
%       X(k+1) = X(k) + drift(t_k, X(k))*h
%                       + diffusion(t_k, X(k))*dW(k).
%
%   The Brownian increments are supplied externally. This makes it possible
%   to reuse the same Brownian path in strong-error comparisons.
%
%   Inputs
%   ------
%   drift      Function handle drift(t, x).
%   diffusion  Function handle diffusion(t, x).
%   X0         Scalar initial condition.
%   h          Positive time step.
%   dW         Brownian increments, normally distributed as N(0, h).
%
%   Output
%   -------
%   X          Column vector containing the complete numerical trajectory.

validateattributes(X0, {'numeric'}, {'scalar', 'real', 'finite'}, mfilename, 'X0');
validateattributes(h, {'numeric'}, {'scalar', 'real', 'finite', 'positive'}, mfilename, 'h');
validateattributes(dW, {'numeric'}, {'vector', 'real', 'finite'}, mfilename, 'dW');

if ~isa(drift, 'function_handle') || ~isa(diffusion, 'function_handle')
    error('euler_maruyama:InvalidCoefficient', ...
        'The drift and diffusion coefficients must be function handles.');
end

dW = dW(:);
N = numel(dW);

X = zeros(N + 1, 1);
X(1) = X0;

for k = 1:N
    t_k = (k - 1)*h;
    X(k + 1) = X(k) ...
        + drift(t_k, X(k))*h ...
        + diffusion(t_k, X(k))*dW(k);
end

end
