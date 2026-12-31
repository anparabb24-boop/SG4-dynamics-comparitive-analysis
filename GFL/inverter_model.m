function dxdt = inverter_model(t, x, p, t_step, P_star_i, Q_star_i, P_star_f, Q_star_f)
% -------------------------------------------------------------------------
% Defines the system of 15 non-linear differential equations for the
% grid-tied inverter.
%
% This function is called by the ODE solver (e.g., ode45).
%
% Inputs:
%   t       - current time
%   x       - 15x1 state vector
%   p       - struct containing system and controller parameters
%   t_step  - time of the step change in power command
%   ... P*/Q* values for the step change
%
% Output:
%   dxdt    - 15x1 vector of state derivatives
% -------------------------------------------------------------------------

% --- Unpack the state vector ---
P       = x(1);
Q       = x(2);
vod_f   = x(3);
phi_PLL = x(4);
delta   = x(5);
phi_P   = x(6);
phi_Q   = x(7);
gamma_d = x(8);
gamma_q = x(9);
i_ld    = x(10);
i_lq    = x(11);
i_od    = x(12);
i_oq    = x(13);
v_od    = x(14);
v_oq    = x(15);

% --- Power Commands (with step at t_step) ---
if t < t_step
    P_star = P_star_i;
    Q_star = Q_star_i;
else
    P_star = P_star_f;
    Q_star = Q_star_f;
end

% --- Algebraic Equations from Controller Blocks ---

% 1. PLL (Eq. 25)
w_PLL = p.wn - p.kp_PLL * vod_f + p.ki_PLL * phi_PLL;

% 2. Power Controller (Eq. 26-27)
% Note: The paper has a derivative term in the PI controller output,
% which is non-standard. We implement the standard form which is
% more common and results from the state definitions.
% i_lq* = ki*phi_p + kp*(P* - P)
% i_ld* = ki*phi_q + kp*(Q* - Q)
i_lq_star = p.ki_pq * phi_P + p.kp_pq * (P_star - P);
i_ld_star = p.ki_pq * phi_Q + p.kp_pq * (Q_star - Q);

% 3. Current Controller (Eq. 28-30)
% Same note as above for the standard PI implementation.
v_id_star = -w_PLL * p.Lf * i_lq + p.ki_c * gamma_d + p.kp_c * (i_ld_star - i_ld);
v_iq_star =  w_PLL * p.Lf * i_ld + p.ki_c * gamma_q + p.kp_c * (i_lq_star - i_lq);
v_id = v_id_star; % Assuming ideal VSI
v_iq = v_iq_star; % Assuming ideal VSI

% 4. Grid Voltage (v_b)
% The PLL aligns the q-axis with the grid voltage vector.
% The transformation from global (D,Q) to local (d,q) is handled by delta.
% Assuming grid is at angle 0 in global frame: v_bD=0, v_bQ=V_grid
% Using Eq. 37 to transform to local frame:
v_bd =  sin(delta) * p.V_grid;
v_bq =  cos(delta) * p.V_grid;

% --- State Derivatives (dx/dt) ---
dxdt = zeros(15,1);

% Average Power Calculation (Eq. 20-21)
dxdt(1) = -p.wc * P + 1.5 * p.wc * (v_od * i_od + v_oq * i_oq); % dP/dt
dxdt(2) = -p.wc * Q + 1.5 * p.wc * (v_oq * i_od - v_od * i_oq); % dQ/dt

% PLL (Eq. 22-24)
dxdt(3) = p.wc_PLL * v_od - p.wc_PLL * vod_f; % dvod_f/dt
dxdt(4) = -vod_f;                            % dphi_PLL/dt
dxdt(5) = w_PLL - p.wn;                      % ddelta/dt (relative to synchronous frame)

% Power Controller Integrators (Eq. 26-27, rearranged)
dxdt(6) = P_star - P; % dphi_P/dt
dxdt(7) = Q_star - Q; % dphi_Q/dt

% Current Controller Integrators (Eq. 28, 30, rearranged)
dxdt(8) = i_ld_star - i_ld; % dgamma_d/dt
dxdt(9) = i_lq_star - i_lq; % dgamma_q/dt

% LCL Filter and Coupling Inductor (Eq. 31-35)
% Note: The paper's capacitor equations (34, 35) include derivative terms
% of currents (Rd*di/dt). This creates an algebraic loop. A more standard
% and stable model moves the damping resistor in series with the capacitor.
% For this implementation, we will follow the paper's equations directly,
% but this can sometimes cause numerical stiffness.
di_ld_dt = (1/p.Lf) * (-p.rf * i_ld + v_id - v_od) + w_PLL * i_lq;
di_lq_dt = (1/p.Lf) * (-p.rf * i_lq + v_iq - v_oq) - w_PLL * i_ld;

dxdt(10) = di_ld_dt; % di_ld/dt
dxdt(11) = di_lq_dt; % di_lq/dt
dxdt(12) = (1/p.Lc) * (-p.rc * i_od + v_od - v_bd) + w_PLL * i_oq; % di_od/dt
dxdt(13) = (1/p.Lc) * (-p.rc * i_oq + v_oq - v_bq) - w_PLL * i_od; % di_oq/dt

di_od_dt = dxdt(12);
di_oq_dt = dxdt(13);

dxdt(14) = (1/p.Cf) * (i_ld - i_od) + w_PLL * v_oq + p.Rd * (di_ld_dt - di_od_dt); % dv_od/dt
dxdt(15) = (1/p.Cf) * (i_lq - i_oq) - w_PLL * v_od + p.Rd * (di_lq_dt - di_oq_dt); % dv_oq/dt

end

