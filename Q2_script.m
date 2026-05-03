%% Numerical Simulation of the Ornstein-Uhlenbeck Process
% We consider the Ornstein-Uhlenbeck (OU) SDE:
%
% dX(t) = -alpha * X(t) dt + sqrt(2*sigma) dW(t),   X(0) = X0
% 
% its solution X(t) is ergodic and its distribution
% converges as t -> inf to the invariant measure:
%
% mu_inf = N(0, sigma/alpha)
%
% with probability density function:
%
% rho_inf(x) = sqrt(alpha/(2*pi*sigma)) * exp(-alpha*x^2 / (2*sigma))
%
% With this script we approximate M = 1e4 independent realisations of X(t) on [0,T] with
% T = 1e3, using the Euler-Maruyama (EM) scheme with step h = 2^{-9}.
% Parameters: alpha = 1, sigma = 1, X0 = 0.
clear; close all; clc;

%% Parameters
alpha = 1; % drift coefficient
sigma = 1; % diffusion coefficient
X0 = 0; % initial condition
T = 1e3; % final time (large enough to reach stationarity)
h = 2^(-9); % EM time step
M = 1e4; % number of independent realisations
N = round(T/h); % number of time steps

%% Function handles for drift and diffusion
f = @(t, x) -alpha * x;
g = @(t, x)  sqrt(2*sigma) * ones(size(x));

%% Loop over realizations and save final value
X_T = zeros(M, 1);
fprintf('Running %d Euler-Maruyama realisations\n', M);
tic
for m = 1:M
    dW          = sqrt(h) * randn(N, 1); % one BM realisation
    Y      = euler_maruyama(f, g, X0, h, dW); % full path (N+1 x 1)
    X_T(m)      = Y(end); % keep only X(T)
    % X_path is overwritten at next iteration
end
fprintf('Done in %.1f s\n\n', toc);
 
%% Invariant density
rho_inf = @(x) sqrt(alpha / (2*pi*sigma)) .* exp(-alpha .* x.^2 / (2*sigma));
%% Plots (LLM)
figure('Name', 'Q2 - Histogram vs Invariant Density', 'Color', 'w'); 

h_plot = histogram(X_T, 80, ...
    'Normalization', 'pdf', ...
    'FaceColor',     [0.2 0.5 0.8], ...
    'EdgeColor',     'w', ... 
    'FaceAlpha',     0.7);
hold on;

x_plot = linspace(min(X_T) - 1, max(X_T) + 1, 1000); 
plot(x_plot, rho_inf(x_plot), 'Color', [0.85 0.1 0.1], 'LineWidth', 2);


ax = gca;
ax.FontSize = 12;
ax.TickLabelInterpreter = 'latex';
ax.Box = 'off';
ax.LineWidth = 1.2;
margin = 0.15 * (max(X_T) - min(X_T)); 
xlim([min(X_T) - margin, max(X_T) + margin]);
ylim([0, max(rho_inf(x_plot)) * 1.25]); 

grid on;
ax.GridAlpha = 0.3;
ax.GridLineStyle = '--';

legend('EM-computed X(T) histogram', 'Theoretical $\mu_\infty$', ...
    'Interpreter', 'latex', 'FontSize', 12, 'Location', 'northeast', ...
    'EdgeColor', 'none', 'Color', 'none');

xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 15);
ylabel('$p(x)$', 'Interpreter', 'latex', 'FontSize', 15);

line1 = '\textbf{Invariant Measure Verification}';
line2 = sprintf('$\\alpha=%.0f, \\sigma=%.0f, T=10^3, h=2^{-9}, M=10^4$', alpha, sigma);

title({line1, line2}, 'Interpreter', 'latex', 'FontSize', 13);
           
hold off;
%% Numerical verification of mean and variance
fprintf('--- Numerical check against mu_inf = N(0, sigma/alpha) ---\n');
fprintf('  Theoretical mean : %6.4f  |  Sample mean : %6.4f\n', 0,           mean(X_T));
fprintf('  Theoretical var  : %6.4f  |  Sample var  : %6.4f\n', sigma/alpha,  var(X_T));
 