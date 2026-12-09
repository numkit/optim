// embedded_fzero_a.cpp — fzero entry point, evaluator, and bracket finder.

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kFzeroAMSource = R"NKM(
function [x, fval, exitflag, output] = fzero(fn, x0, options, varargin)
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:fzero:notHandle', 'fzero: first argument must be a function handle');
  end
  if nargin > 3
    extra = varargin;
  else
    extra = {};
  end
  tol = eps;
  if nargin >= 3 && isstruct(options) && isfield(options, 'TolX') && ~isempty(options.TolX)
    tol = options.TolX;
  end
  fcount = 0;
  it = 0;
  if numel(x0) == 1
    [a, b, fa, fb, fc_b] = NUMKIT_fzero_bracket(fn, x0, extra);
    fcount = fcount + fc_b;
    if a == b
      x = a;
      fval = fa;
    else
      if a > b
        t = a; a = b; b = t;
        ft = fa; fa = fb; fb = ft;
      end
      [x, fval, it, fc_r] = NUMKIT_fzero_brent(fn, a, b, fa, fb, tol, extra);
      fcount = fcount + fc_r;
    end
  elseif numel(x0) == 2
    a = x0(1); b = x0(2);
    if ~(isfinite(a) && isfinite(b)) || a >= b
      error('numkit:fzero:badInterval', 'fzero: interval [a, b] must satisfy a < b and be finite');
    end
    fa = NUMKIT_fz_eval(fn, a, extra);
    fb = NUMKIT_fz_eval(fn, b, extra);
    fcount = 2;
    [x, fval, it, fc_r] = NUMKIT_fzero_brent(fn, a, b, fa, fb, tol, extra);
    fcount = fcount + fc_r;
  else
    error('numkit:fzero:badX0', 'fzero: 2nd argument must be a scalar x0 or a 2-element interval [a, b]');
  end
  exitflag = 1;
  output = struct('iterations', it, 'funcCount', fcount, 'algorithm', 'bisection, interpolation', 'message', 'Zero found.');
end

function y = NUMKIT_fz_eval(fn, pt, extra)
  if isempty(extra)
    y = fn(pt);
  else
    y = fn(pt, extra{:});
  end
end

function [a, b, fa, fb, fcount] = NUMKIT_fzero_bracket(fn, x0, extra)
  if ~isfinite(x0)
    error('numkit:fzero:badX0', 'fzero: x0 must be finite');
  end
  if x0 == 0
    dx = 0.02;
  else
    dx = x0 / 50;
  end
  a = x0; b = x0;
  fa = NUMKIT_fz_eval(fn, a, extra);
  fb = fa;
  fcount = 1;
  if fa == 0
    return;
  end
  twosqrt = sqrt(2);
  for i = 1:200
    dx = twosqrt * dx;
    a = x0 - dx;
    fa = NUMKIT_fz_eval(fn, a, extra);
    fcount = fcount + 1;
    if fa == 0
      b = a; fb = fa; return;
    end
    if (fa > 0) ~= (fb > 0)
      return;
    end
    b = x0 + dx;
    fb = NUMKIT_fz_eval(fn, b, extra);
    fcount = fcount + 1;
    if fb == 0
      a = b; fa = fb; return;
    end
    if (fa > 0) ~= (fb > 0)
      return;
    end
  end
  error('numkit:fzero:noBracket', 'fzero: failed to find a bracket containing a sign change near x0');
end
)NKM";

} // namespace

void registerEmbeddedFzeroA(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kFzeroAMSource));
}

} // namespace numkit::optim::detail
