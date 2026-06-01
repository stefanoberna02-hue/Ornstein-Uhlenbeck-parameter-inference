%%
clc; clear all; close all;
%% Parameters
alpha = 1; sigma = 1; T = 1e3; h = 2^(-10);
f = @(t,x) -alpha * x;
g = @(t,x) sqrt(2*sigma);
X0 = 0;
N = T / h;
%% Brownian motion realization
dW = sqrt(h) * randn(N, 1);
%%
X_exact_ish = euler_maruyama(f, g, X0, h, dW);
%%
i_values    = 0:7;
n_delta     = length(i_values);
alpha_hat   = zeros(n_delta, 1);
sigma_hat   = zeros(n_delta, 1);
Delta_vec   = 2.^(-i_values);
%%
for idx = 1:n_delta
    i     = i_values(idx);
    Delta = 2^(-i);
    stride = round(Delta / h);
    X_tilde = X_exact_ish(1:stride:end);
    N_obs   = length(X_tilde) - 1;
 
    Xn  = X_tilde(1:end-1);
    Xn1 = X_tilde(2:end);
 
    sigma_hat(idx) = sum((Xn1 - Xn).^2) / (2 * Delta * N_obs);
 
    alpha_hat(idx) = -sum(Xn .* (Xn1 - Xn)) / (Delta * sum(Xn.^2));
 
    fprintf('Delta = 2^{-%d}: alpha_hat = %.4f,  sigma_hat = %.4f\n', ...
            i, alpha_hat(idx), sigma_hat(idx));
end

%% Plots
figure('Name','Q5 - Estimators vs sampling rate','NumberTitle','off');
 
subplot(1,2,1);
semilogx(Delta_vec, alpha_hat, 'b-o', 'LineWidth', 1.8, 'MarkerSize', 6);
hold on;
yline(alpha, 'r--', 'LineWidth', 1.8);
xlabel('$\Delta$',          'Interpreter','latex','FontSize',13);
ylabel('$\hat{\alpha}^\Delta_N$','Interpreter','latex','FontSize',13);
title('Estimator $\hat{\alpha}^\Delta_N$ vs $\Delta$','Interpreter','latex','FontSize',13);
legend('$\hat{\alpha}^\Delta_N$','True $\alpha=1$','Interpreter','latex','FontSize',12,'Location','southeast');
grid on; set(gca,'XDir','reverse');   % small Delta on the right
 
subplot(1,2,2);
semilogx(Delta_vec, sigma_hat, 'b-o', 'LineWidth', 1.8, 'MarkerSize', 6);
hold on;
yline(sigma, 'r--', 'LineWidth', 1.8);
xlabel('$\Delta$',          'Interpreter','latex','FontSize',13);
ylabel('$\hat{\sigma}^\Delta_N$','Interpreter','latex','FontSize',13);
title('Estimator $\hat{\sigma}^\Delta_N$ vs $\Delta$','Interpreter','latex','FontSize',13);
legend('$\hat{\sigma}^\Delta_N$','True $\sigma=1$','Interpreter','latex','FontSize',12,'Location','southeast');
grid on; set(gca,'XDir','reverse');
 
sgtitle(['Q5: Estimators vs sampling rate $\Delta = 2^{-i}$, $i=0,\ldots,7$' ...
         newline '$\alpha=1,\;\sigma=1,\;T=10^3,\;h=2^{-10}$'], ...
        'Interpreter','latex','FontSize',13);
 