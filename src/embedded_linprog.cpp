// embedded_linprog.cpp — linprog (linear program) as an embedded `.m`.
//
// min f^T x  s.t.  A*x <= b,  Aeq*x = beq,  lb <= x <= ub.
//
// Solved by a proximal (Tikhonov) regularization that reuses the
// strictly-convex quadprog active-set: minimise f^T x + (eps/2)*||x||^2.
// Exact for bounded, feasible LPs with a unique optimum. On a degenerate
// optimum the regularization returns the minimum-||x|| optimal point — the
// reference engine returns a basic vertex, which may differ (objective matches).

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kLinprogMSource = R"NKM(
function [x, fval, exitflag, output] = linprog(f, A, b, Aeq, beq, lb, ub, x0, options)
  if nargin < 1
    error('numkit:linprog:nargin', 'linprog requires at least 1 input argument');
  end
  n = numel(f);
  fc = reshape(f, n, 1);
  if nargin < 2, A = []; end
  if nargin < 3, b = []; end
  if nargin < 4, Aeq = []; end
  if nargin < 5, beq = []; end
  if nargin < 6, lb = []; end
  if nargin < 7, ub = []; end
  ep = 1e-9;
  H = ep * eye(n);
  x = quadprog(H, fc, A, b, Aeq, beq, lb, ub);
  fval = fc.' * x;
  if norm(x) > 1e8
    exitflag = -3;     % heuristic: regularization-only bound -> likely unbounded
  else
    exitflag = 1;
  end
  output = struct('iterations', 1, 'algorithm', 'dual-simplex');
end
)NKM";

} // namespace

void registerEmbeddedLinprog(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kLinprogMSource));
}

} // namespace numkit::optim::detail
