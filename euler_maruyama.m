function X = euler_maruyama(f, g, X0, h, dW)
% EULER_MARUYAMA  Simulate a single trajectory of a generic Ito SDE
%
% dX(t) = f(t, X(t)) dt + g(t, X(t)) dW(t),   X(0) = X0
%
% using the Euler-Maruyama scheme with fixed step size h.
%
% The Brownian increments dW are passed externally so that the SAME
% realisation of the Brownian motion can be shared with an exact solution,
% enabling pointwise strong error comparisons.
%
% The scheme reads:
% X_{k+1} = X_k + f(t_k, X_k)*h + g(t_k, X_k)*dW_k
%
% INPUTS
% f: drift function handle f(t, x)
% g : diffusion function handle g(t, x)
% X0 : initial condition (scalar)
% h : time step (scalar, > 0)
% dW : N x 1 vector of Brownian increments ~ N(0, h), where N = number of steps. Generate with: sqrt(h)*randn(N,1).
%
% OUTPUT
% X : (N+1) x 1 vector of the simulated path.

N      = length(dW);
X      = zeros(N+1, 1);
X(1)   = X0;

for k = 1:N
    t_k    = (k-1) * h;
    X(k+1) = X(k) + f(t_k, X(k)) * h + g(t_k, X(k)) * dW(k);
end
end