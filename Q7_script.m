clear; clc; close all;

rng(0);

%% Folder for saving plots

% Path of this script, not the path from which MATLAB is launched
script_path = mfilename('fullpath');

if isempty(script_path)
    script_folder = pwd;
else
    script_folder = fileparts(script_path);
end

plot_folder = fullfile(script_folder, 'plots');

if ~exist(plot_folder, 'dir')
    mkdir(plot_folder);
end

%% Data

alpha = 1;
sigma = 1;
X0 = 0;

T = 1e3;

%% ------------------------------------------------------------
%  Q7 - 1
%  One long trajectory, different Deltas
% ------------------------------------------------------------

h = 2^(-10);
Nfine = round(T/h);

f = @(t, x) -alpha*x;
g = @(t, x) sqrt(2*sigma)*ones(size(x));

fprintf('Q7.1: generating one EM trajectory with h = 2^{-10}\n');
tic
dW = sqrt(h)*randn(Nfine, 1);
X = euler_maruyama(f, g, X0, h, dW);
fprintf('Done in %.1f seconds\n\n', toc);

Delta_vec = 2.^(-(0:7));
alpha_est = zeros(size(Delta_vec));
Nobs_vec = zeros(size(Delta_vec));

for i = 1:length(Delta_vec)

    Delta = Delta_vec(i);

    % Since h = 2^{-10} and Delta = 2^{-i}, Delta/h is an integer
    ratio = round(Delta/h);

    % Synthetic observations X(n Delta)
    Xobs = X(1:ratio:end);

    Xn = Xobs(1:end-1);
    Xnp1 = Xobs(2:end);

    Sxx = sum(Xn.^2);
    Sxy = sum(Xn.*Xnp1);

    alpha_est(i) = -(1/Delta)*log(Sxy/Sxx);
    Nobs_vec(i) = length(Xn);

end

disp(table(Delta_vec(:), Nobs_vec(:), alpha_est(:), ...
    'VariableNames', {'Delta', 'Nobs', 'alpha_est'}));

%% Plot for Q7.1

fig1 = figure;
plot(Delta_vec, alpha_est, 's-', 'LineWidth', 2);
hold on;
plot(Delta_vec, alpha*ones(size(Delta_vec)), '--', 'LineWidth', 2);

set(gca, 'XScale', 'log');
set(gca, 'XDir', 'reverse');
grid on;

xlabel('$\Delta$', 'Interpreter', 'latex');
ylabel('$\widetilde{\alpha}^{\Delta}_N$', 'Interpreter', 'latex');

legend('Estimator', 'Exact $\alpha$', ...
    'Location', 'best', ...
    'Interpreter', 'latex');

title('Q7.1 - Drift estimator for different sampling rates');

save_plot_safe(fig1, plot_folder, 'Q7_1_alpha_estimator');

%% ------------------------------------------------------------
%  Q7 - 2
%  CLT verification with Delta = 1 and M independent trajectories
%  Data generated with Euler-Maruyama
% ------------------------------------------------------------

Delta = 1;
Nobs = round(T/Delta);
M = 1e4;

% EM fine step used to generate the synthetic observations
h_CLT = 2^(-9);

fprintf('\nQ7.2: generating %d independent EM trajectories\n', M);
fprintf('Sampling rate Delta = %.4f, EM step h = 2^{-9}\n', Delta);

% Number of EM sub-steps between two observations
ratio_CLT = round(Delta/h_CLT);

if abs(ratio_CLT*h_CLT - Delta) > 1e-12
    error('Delta/h_CLT must be an integer.');
end

% One EM step for the OU process is
% Y_{k+1} = (1 - alpha*h) Y_k + sqrt(2*sigma) DeltaW_k.
%
% Instead of explicitly performing ratio_CLT small steps between
% X_n and X_{n+1}, we use the exact transition of the EM chain
% after ratio_CLT steps. This is still Euler-Maruyama, only aggregated.

em_factor = 1 - alpha*h_CLT;

phi_EM = em_factor^ratio_CLT;

var_transition_EM = 2*sigma*h_CLT * ...
    (1 - em_factor^(2*ratio_CLT)) / (1 - em_factor^2);

Sxx = zeros(M, 1);
Sxy = zeros(M, 1);

Xcurrent = X0*ones(M, 1);

tic
for n = 1:Nobs

    Xold = Xcurrent;

    % EM approximation sampled every Delta
    Xcurrent = phi_EM*Xold + sqrt(var_transition_EM)*randn(M, 1);

    Sxx = Sxx + Xold.^2;
    Sxy = Sxy + Xold.*Xcurrent;

end
fprintf('Done in %.1f seconds\n\n', toc);

ratio = Sxy./Sxx;

% The estimator is defined when the empirical ratio is positive.
valid = ratio > 0;

alpha_est_CLT = NaN(M, 1);
alpha_est_CLT(valid) = -(1/Delta)*log(ratio(valid));

fprintf('Valid estimators: %d out of %d\n', sum(valid), M);

Z = sqrt(Nobs)*(alpha_est_CLT(valid) - alpha);

% The theoretical variance in the assignment is the OU one.
% Since h_CLT is small, the EM-generated data should be very close.
Sigma = (exp(2*alpha*Delta) - 1)/(Delta^2);

fprintf('Theoretical mean of Z: %.4f\n', 0);
fprintf('Sample mean of Z     : %.4f\n', mean(Z));
fprintf('Theoretical var of Z : %.4f\n', Sigma);
fprintf('Sample var of Z      : %.4f\n', var(Z));

%% Plot for Q7.2

z_plot = linspace(min(Z), max(Z), 1000);
normal_density = (1/sqrt(2*pi*Sigma))*exp(-z_plot.^2/(2*Sigma));

fig2 = figure;
histogram(Z, 60, 'Normalization', 'pdf');
hold on;
plot(z_plot, normal_density, 'LineWidth', 2);

grid on;

xlabel('$z$', 'Interpreter', 'latex');
ylabel('density');

legend('Histogram of $\sqrt{N}(\widetilde{\alpha}_N^\Delta - \alpha)$', ...
    '$\mathcal{N}(0,\Sigma)$', ...
    'Location', 'best', ...
    'Interpreter', 'latex');

title('Q7.2 - Central limit theorem verification');

save_plot_safe(fig2, plot_folder, 'Q7_2_CLT_histogram');

%% ------------------------------------------------------------
%  Local function for saving plots
% ------------------------------------------------------------

function save_plot_safe(fig_handle, plot_folder, file_name)

    png_file = fullfile(plot_folder, [file_name, '.png']);
    fig_file = fullfile(plot_folder, [file_name, '.fig']);

    % Delete old files first. This avoids possible issues when overwriting.
    if exist(png_file, 'file')
        delete(png_file);
    end

    if exist(fig_file, 'file')
        delete(fig_file);
    end

    % Make figure background white and fix a reasonable size.
    set(fig_handle, 'Color', 'w');
    set(fig_handle, 'Units', 'pixels');
    set(fig_handle, 'Position', [200, 200, 900, 650]);

    % Force MATLAB to finish drawing before capturing the figure.
    drawnow;
    pause(0.2);

    % Save PNG without exportgraphics/saveas/print.
    frame = getframe(fig_handle);
    imwrite(frame.cdata, png_file);

    % Save editable MATLAB figure.
    savefig(fig_handle, fig_file);

end