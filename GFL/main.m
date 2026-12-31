% -------------------------------------------------------------------------
% MATLAB script to simulate the full 15th-order grid-tied inverter
% based on the model described in the paper:
% "Reduced-Order Small-Signal Model of Microgrid Systems"
% by Md. Rasheduzzaman, J. A. Mueller, and J. W. Kimball
%
% This script sets up parameters, runs the ODE solver, and plots results.
% -------------------------------------------------------------------------

clear; clc; 

% --- Define System Parameters (from Tables I and II) ---
% Controller Gains (Table I)
p.kp_pq = 0.01;
p.ki_pq = 0.10;
p.kp_c = 1.00;
p.ki_c = 100;
p.kp_PLL = 0.25;
p.ki_PLL = 2.00;

% System Parameters (Table II)
p.Lf = 4.20e-3;   % Inverter-side inductor
p.rf = 0.5;       % Inverter-side inductor resistance
p.Lc = 0.60e-3;   % Grid-side inductor
p.rc = 0.425;     % Grid-side inductor resistance
p.Cf = 15e-6;     % Filter capacitor
p.Rd = 2.025;     % Damping resistor
p.wc = 50.26;     % LPF corner frequency for P,Q
p.wn = 377;       % Nominal grid angular frequency (60 Hz)
p.wc_PLL = 7853.98; % LPF corner frequency for PLL
p.V_grid = 83.3;  % Grid voltage (line-to-neutral peak), from linearization point

% --- Simulation Setup ---
t_start = 0;
t_end = 10;
t_step_P = 3.0; % Time to step the power command

% Command inputs (active and reactive power)
P_star_initial = 1000;
Q_star_initial = 0;
P_star_final = 2000; % [W]
Q_star_final = 500;  % [Var]

% --- Initial Conditions ---
% State vector x = [P, Q, vod_f, phi_PLL, delta, phi_P, phi_Q, gamma_d, gamma_q, i_ld, i_lq, i_od, i_oq, v_od, v_oq]'
% We start from a steady state with 0 power output.
% The PLL is assumed to be locked.
x0 = zeros(15, 1);
x0(15) = p.V_grid; % v_oq is aligned with grid voltage

% --- Run Simulation ---
% Use ode45 solver for non-stiff problems. If the simulation is slow or
% has trouble converging, ode15s (for stiff problems) might be better.
options = odeset('RelTol', 1e-4, 'AbsTol', 1e-6);
[t, x] = ode45(@(t,x) inverter_model(t, x, p, t_step_P, P_star_initial, Q_star_initial, P_star_final, Q_star_final), [t_start t_end], x0, options);

% --- Unpack Results ---
P_sim     = x(:,1);
Q_sim     = x(:,2);
i_ld_sim  = x(:,10);
i_lq_sim  = x(:,11);
i_od_sim  = x(:,12);
i_oq_sim  = x(:,13);
v_od_sim  = x(:,14);
v_oq_sim  = x(:,15);
delta_sim = x(:,5);
w_PLL_sim = zeros(size(t));

% Recalculate PLL frequency for plotting
for i = 1:length(t)
    vod_f   = x(i,3);
    phi_PLL = x(i,4);
    w_PLL_sim(i) = p.wn - p.kp_PLL * vod_f + p.ki_PLL * phi_PLL;
end

% --- Plot Results ---
figure('Name', 'Grid-Tied Inverter Simulation Results', 'NumberTitle', 'off');

% Active and Reactive Power
subplot(2,2,1);
plot(t, P_sim, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, Q_sim, 'r--', 'LineWidth', 1.5);
title('Active and Reactive Power');
xlabel('Time (s)');
ylabel('Power (W, Var)');
legend('P_{sim}', 'Q_{sim}');
grid on;
%xlim([t_step_P-0.2, t_step_P+0.8]);

% Inverter-side Inductor Currents (i_l)
subplot(2,2,2);
plot(t, i_ld_sim, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, i_lq_sim, 'r--', 'LineWidth', 1.5);
title('Inverter-Side Currents (dq-frame)');
xlabel('Time (s)');
ylabel('Current (A)');
legend('i_{ld}', 'i_{lq}');
grid on;
%xlim([t_step_P-0.2, t_step_P+0.8]);

% Output (Grid-side) Currents (i_o)
subplot(2,2,3);
plot(t, i_od_sim, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, i_oq_sim, 'r--', 'LineWidth', 1.5);
title('Grid-Side Output Currents (dq-frame)');
xlabel('Time (s)');
ylabel('Current (A)');
legend('i_{od}', 'i_{oq}');
grid on;
%xlim([t_step_P-0.2, t_step_P+0.8]);

% Output Capacitor Voltages (v_o)
subplot(2,2,4);
plot(t, v_od_sim, 'b-', 'LineWidth', 1.5);
hold on;
plot(t, v_oq_sim, 'r--', 'LineWidth', 1.5);
title('Capacitor Voltages (dq-frame)');
xlabel('Time (s)');
ylabel('Voltage (V)');
legend('v_{od}', 'v_{oq}');
grid on;
%xlim([t_step_P-0.2, t_step_P+0.8]);

sgtitle('Simulation of 15th Order Grid-Tied Inverter');

