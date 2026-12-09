// embedded_quadprog.cpp — quadprog (quadratic program) as an embedded `.m`.
// Matches the reference engine quadprog solution for strictly convex PD H.

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kQuadprogMSource = R"NKM(
function [x, fval, exitflag] = quadprog(H, f, A, b, Aeq, beq, lb, ub, x0)
  if nargin < 2
    error('numkit:quadprog:nargin', 'quadprog requires at least 2 input arguments');
  end
  n = size(H, 1);
  f = reshape(f, n, 1);
  C = zeros(0, n); d = zeros(0, 1);
  if nargin >= 4 && ~isempty(A)
    C = [C; A]; d = [d; reshape(b, numel(b), 1)];
  end
  if nargin >= 8 && ~isempty(ub)
    C = [C; eye(n)]; d = [d; reshape(ub, n, 1)];
  end
  if nargin >= 7 && ~isempty(lb)
    C = [C; -eye(n)]; d = [d; -reshape(lb, n, 1)];
  end
  if nargin >= 6 && ~isempty(Aeq)
    Be = Aeq; ce = reshape(beq, numel(beq), 1);
  else
    Be = zeros(0, n); ce = zeros(0, 1);
  end
  x = NUMKIT_qp_admm(H, f, C, d, Be, ce, n);
  fval = 0.5 * x.' * H * x + f.' * x;
  exitflag = 1;
end

function [x, mu] = NUMKIT_qp_kkt(H, f, Amat, cvec, n)
  k = size(Amat, 1);
  if k == 0
    x = -(H \ f); mu = zeros(0, 1); return;
  end
  At = transpose(Amat);
  % Primal-dual KKT regularisation (the OSQP trick): a tiny -delta*I on
  % the multiplier block makes the saddle system quasi-definite.
  delta = 1e-12;
  Z = -delta * eye(k);
  K = [H, At; Amat, Z];
  rhs = [-f; cvec];
  sol = K \ rhs;
  x = sol(1:n);
  mu = sol(n+1:end);
end

function x = NUMKIT_qp_admm(H, f, C, d, Be, ce, n)
  % OSQP-style ADMM (no feasible start needed, rank-deficiency-tolerant)
  % followed by an exact POLISH on the active set via NUMKIT_qp_kkt.
  A = [C; Be];
  mA = size(A, 1);
  l = [-inf(size(C, 1), 1); ce];
  u = [d; ce];
  if mA == 0
    [x, ~] = NUMKIT_qp_kkt(H, f, zeros(0, n), zeros(0, 1), n);
    return;
  end
  rho = 0.1; sig = 1e-6;
  K = H + rho * (A' * A) + sig * eye(n);
  x = zeros(n, 1); z = zeros(mA, 1); y = zeros(mA, 1);
  for it = 1:4000
    x = K \ (-f + rho * A' * (z - y / rho) + sig * x);
    w = A * x + y / rho;
    z = min(max(w, l), u);
    y = y + rho * (A * x - z);
    rz = A * x - z;
    pr = norm(rz, inf);
    dr = norm(H * x + f + A' * y, inf);
    if pr < 1e-9 && dr < 1e-9
      break;
    end
  end
  % POLISH: rows where z clamped to a (finite) bound are the active set.
  act = find((w <= l + 1e-7 & ~isinf(l)) | (w >= u - 1e-7 & ~isinf(u)));
  if isempty(act)
    return;
  end
  bact = zeros(numel(act), 1);
  for k = 1:numel(act)
    if w(act(k)) >= u(act(k)) - 1e-7
      bact(k) = u(act(k));
    else
      bact(k) = l(act(k));
    end
  end
  [xp, ~] = NUMKIT_qp_kkt(H, f, A(act, :), bact, n);
  feas = max([C * xp - d; abs(Be * xp - ce)]);
  % Accept the polish on FEASIBILITY alone (ADMM iterate can sit slightly infeasible).
  if isempty(feas) || max(feas) < 1e-7
    x = xp;
  end
end
)NKM";

} // namespace

void registerEmbeddedQuadprog(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kQuadprogMSource));
}

} // namespace numkit::optim::detail
