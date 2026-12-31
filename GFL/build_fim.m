% -------------------------------------------------------------------------
% Fisher Information Matrix (FIM) for the 15th-order inverter model
%
% Parameters theta : 14 controller / filter / LCL parameters (log scale)
% QoIs xi          : P(t_k), Q(t_k), i_od(t_k), i_oq(t_k), f_PLL(t_k)
% Noise model      : independent additive Gaussian noise, so that
%                    FIM = J'*J,  J = d(y/sigma)/d(log theta)
%                    (Eq. 1 of Transtrum's MBAM paper)
%
% Requires inverter_model_mpc.m on the path (MATLAB R2016b+).
% Scenarios, steady state and simulation follow main_mpc.m.
% -------------------------------------------------------------------------
clear; clc; close all;

%% 1. Nominal parameters (same as main_mpc.m)
p.kp_pq = 0.01;   p.ki_pq = 0.10;
p.kp_c  = 1.00;   p.ki_c  = 100;
p.kp_PLL = 0.25;  p.ki_PLL = 2.00;
p.Lf = 4.20e-3;   p.rf = 0.5;
p.Lc = 0.60e-3;   p.rc = 0.425;
p.Cf = 15e-6;     p.Rd = 2.025;
p.wc = 50.26;     p.wn = 377;
p.wc_PLL = 7853.98;
p.V_grid = 83.3;
p.Lg = 0;  p.rg = 0;
p.use_limiter = false;
p.I_max       = 25;
p.power_ctrl  = 'pi';

%% 2. Settings
names = {'kp_pq','ki_pq','kp_c','ki_c','kp_PLL','ki_PLL', ...
         'wc','wc_PLL','Lf','rf','Cf','Rd','Lc','rc'};
qoi_names = {'P','Q','i_od','i_oq','f_PLL'};

cfg.scenarios = {'power_step','freq_event','phase_jump','prbs'};%voltage_sag
cfg.Ts     = 1e-4;                     % sample times t_k [s]
cfg.sigma  = [20 20 0.16 0.16 0.01];   % assumed noise std: W, Var, A, A, Hz
cfg.h      = 1e-3;                     % central-difference step in log(theta)
cfg.RelTol = 1e-10;
cfg.AbsTol = 1e-12;

np = numel(names);  nq = numel(qoi_names);  ns = numel(cfg.scenarios);

%% 3. Sensitivities and FIM
J = [];                                 % all scenarios stacked
FIM_s = zeros(np, np, ns);              % contribution of each scenario
S_qoi = zeros(nq, np);                  % squared sensitivity per QoI and parameter

for s = 1:ns
    scn = build_scenario(cfg.scenarios{s}, p);
    fprintf('Scenario %d/%d: %s\n', s, ns, scn.name);

    Js = [];
    for j = 1:np
        fprintf('   d/dlog(%s)\n', names{j});
        pp = p;  pp.(names{j}) = p.(names{j}) * exp( cfg.h);
        pm = p;  pm.(names{j}) = p.(names{j}) * exp(-cfg.h);

        yp = qoi(pp, scn, cfg);        % nT x nq
        ym = qoi(pm, scn, cfg);

        dy = (yp - ym) / (2*cfg.h);
        dy = bsxfun(@rdivide, dy, cfg.sigma);

        if j == 1, Js = zeros(numel(dy), np); end
        Js(:,j) = dy(:);
        S_qoi(:,j) = S_qoi(:,j) + sum(dy.^2, 1)';
    end

    FIM_s(:,:,s) = Js' * Js;
    J = [J; Js]; %#ok<AGROW>
end

FIM = sum(FIM_s, 3);

%% 4. Eigen-decomposition (through the SVD of J, which is more accurate)
[~, Sv, V] = svd(J, 'econ');
[lambda, order] = sort(diag(Sv).^2, 'ascend');
V = V(:, order);
v0 = V(:,1);                            % sloppiest direction
[~, imax] = max(abs(v0));
v0 = v0 * sign(v0(imax));
V(:,1) = v0;

fprintf('\nFIM eigenvalues (smallest first)\n');
fprintf('%12.4e\n', lambda);
fprintf('Condition number: %.3e\n', lambda(end)/lambda(1));

fprintf('\nSmallest eigenvector v0 (in log-parameters)\n');
[~, k] = sort(abs(v0), 'descend');
for i = 1:np
    fprintf('   %-8s %+8.4f\n', names{k(i)}, v0(k(i)));
end

%% 5. Plots
figure('Name', 'FIM');
imagesc(log10(abs(FIM) + eps)); colorbar; axis square;
set(gca, 'XTick', 1:np, 'XTickLabel', names, 'YTick', 1:np, ...
    'YTickLabel', names, 'TickLabelInterpreter', 'none');
xtickangle(45); title('log_{10}|FIM|');

figure('Name', 'Eigenvalues');
semilogy(1:np, lambda, 'ko', 'MarkerFaceColor', 'k'); grid on;
xlabel('index'); ylabel('\lambda'); title('FIM eigenvalue spectrum');

figure('Name', 'Smallest eigenvector');
bar(v0); grid on; ylim([-1 1]);
set(gca, 'XTick', 1:np, 'XTickLabel', names, 'TickLabelInterpreter', 'none');
xtickangle(45); title('v_0 (starting direction of the MBAM geodesic)');

figure('Name', 'Sensitivity by QoI');
imagesc(log10(sqrt(S_qoi) + eps)); colorbar;
set(gca, 'XTick', 1:np, 'XTickLabel', names, 'YTick', 1:nq, ...
    'YTickLabel', qoi_names, 'TickLabelInterpreter', 'none');
xtickangle(45); title('log_{10} sensitivity norm');

%% 6. Save
theta0 = cellfun(@(n) p.(n), names)';
save('fim_results.mat', 'FIM', 'FIM_s', 'J', 'lambda', 'V', 'S_qoi', ...
     'names', 'qoi_names', 'theta0', 'p', 'cfg');

% =========================================================================
%                              LOCAL FUNCTIONS
% =========================================================================
function Y = qoi(p, scn, cfg)
% Simulate one scenario and return [P Q i_od i_oq f_PLL] at the times t_k.
x0 = steady_state(p, scn.u_fun(0));     % depends on theta, so recomputed
X  = simulate(p, scn, x0, cfg);
f_PLL = (p.wn - p.kp_PLL*X(:,3) + p.ki_PLL*X(:,4)) / (2*pi);
Y = [X(:,[1 2 12 13]), f_PLL];
end

% -------------------------------------------------------------------------
function x = steady_state(p, u)
% Newton iteration for the equilibrium at constant input u.
x = zeros(15,1);
x(1) = u(1);  x(2) = u(2);  x(15) = u(3);
x(12) = u(2)/(1.5*u(3));  x(13) = u(1)/(1.5*u(3));
x(10) = x(12);  x(11) = x(13);
x(4)  = (u(4) - p.wn)/p.ki_PLL;
x(6)  = x(13)/p.ki_pq;  x(7) = x(12)/p.ki_pq;

for it = 1:50
    f = inverter_model_mpc(0, x, u, p);
    A = zeros(15);
    for i = 1:15
        h = 1e-6*max(1, abs(x(i)));  e = zeros(15,1);  e(i) = h;
        A(:,i) = (inverter_model_mpc(0, x+e, u, p) - ...
                  inverter_model_mpc(0, x-e, u, p)) / (2*h);
    end
    dx = -(A\f);
    x  = x + dx;
    if max(abs(dx)./max(1, abs(x))) < 1e-9, return; end
end
error('Steady state did not converge.');
end

% -------------------------------------------------------------------------
function X = simulate(p, scn, x0, cfg)
% Segment-by-segment integration, restarting at every discontinuity.
Ts = cfg.Ts;
edges = unique(round([0, scn.t_break(:)', scn.t_end]/Ts)*Ts);
opts  = odeset('RelTol', cfg.RelTol, 'AbsTol', cfg.AbsTol);
x = x0(:);  X = x';
for k = 1:numel(edges)-1
    n0 = round(edges(k)/Ts);  n1 = round(edges(k+1)/Ts);  t1 = n1*Ts;
    ts = (n0:n1)'*Ts;
    if numel(ts) == 2
        tsol = [ts(1); mean(ts); ts(2)];  keep = [1 3];
    else
        tsol = ts;  keep = 1:numel(ts);
    end
    f = @(tt, xx) inverter_model_mpc(tt, xx, scn.u_fun(min(tt, t1 - 1e-9)), p);
    [~, xx] = ode15s(f, tsol, x, opts);
    if size(xx,1) ~= numel(tsol)
        error('ode15s stopped early in scenario %s.', scn.name);
    end
    xx = xx(keep, :);
    X = [X; xx(2:end, :)]; %#ok<AGROW>
    x = xx(end, :)';
end
end

% -------------------------------------------------------------------------
function scn = build_scenario(name, p)
V0 = p.V_grid;  wn = p.wn;
H  = @(t, t0) double(t >= t0 - 1e-12);
P0 = 2000;  Q0 = 0;
scn.name = name;
switch name
    case 'power_step'
        scn.t_end = 10;  scn.t_break = 3;
        scn.u_fun = @(t) [1000 + 1000*H(t,3); 500*H(t,3); V0; wn; 0; 0; 0];

    case 'voltage_sag'
        t_on = 2;  t_off = 2.2;  depth = 0.5;
        scn.t_end = 5;  scn.t_break = [t_on t_off];
        scn.u_fun = @(t) [P0; Q0; V0*(1 - depth*(H(t,t_on) - H(t,t_off))); wn; 0; 0; 0];

    case 'freq_event'
        t_on = 2;  t_r = 1;  df = -1;
        ramp = @(t) df*min(max((t - t_on)/t_r, 0), 1);
        scn.t_end = 8;  scn.t_break = [t_on t_on + t_r];
        scn.u_fun = @(t) [P0; Q0; V0; wn + 2*pi*ramp(t); 0; 0; 0];

    case 'phase_jump'
        scn.t_end = 5;  scn.t_break = 2;
        scn.u_fun = @(t) [P0; Q0; V0; wn; (20*pi/180)*H(t,2); 0; 0];

    case 'prbs'
        Tb = 0.05;  scn.t_end = 10;  nb = ceil(scn.t_end/Tb);
        rng(1);
        bP = sign(randn(nb,1));  bQ = sign(randn(nb,1));  bV = sign(randn(nb,1));
        edges = (0:nb)*Tb;  scn.t_break = edges(2:end-1);
        idx = @(t) min(floor(t/Tb + 1e-9) + 1, nb);
        scn.u_fun = @(t) [1000 + 300*bP(idx(t)); 200*bQ(idx(t)); ...
                          V0*(1 + 0.03*bV(idx(t))); wn; 0; 0; 0];

    otherwise
        error('Unknown scenario "%s".', name);
end
end

load('fim_results.mat', 'V', 'lambda', 'names');
for mode = 1:4
fprintf('\nv_%d (lambda = %.3e)\n', mode-1, lambda(mode));
[~, k] = sort(abs(V(:,mode)), 'descend');
for i = 1:5
fprintf('   %-8s %+8.4f\n', names{k(i)}, V(k(i), mode));
end
end
load('fim_results.mat', 'FIM_s', 'V', 'cfg');
ns = size(FIM_s, 3);
for m = 1:4
fprintf('\nMode v_%d contributions:\n', m-1);
for s = 1:ns
fprintf('  %-12s %.3e\n', cfg.scenarios{s}, V(:,m)' * FIM_s(:,:,s) * V(:,m));
end
end