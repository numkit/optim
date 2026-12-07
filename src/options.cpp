#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/optim.hpp>
#include <numkit/value/error.hpp>

namespace numkit::optim {

Value optimset(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    Value s = Value::structure(mr);
    const Value empty = Value::matrix(0, 0, ValueType::DOUBLE, mr);
    s.field("Display")     = empty;
    s.field("FunValCheck") = empty;
    s.field("MaxFunEvals") = empty;
    s.field("MaxIter")     = empty;
    s.field("OutputFcn")   = empty;
    s.field("PlotFcns")    = empty;
    s.field("TolFun")      = empty;
    s.field("TolX")        = empty;

    keel::usize idx = 0;
    if (idx < args.size() && args[idx].isStruct()) {
        for (const auto &fn : args[idx].fieldNamesInOrder()) s.field(fn) = args[idx].field(fn);
        ++idx;
        while (idx < args.size() && args[idx].isStruct()) {
            for (const auto &fn : args[idx].fieldNamesInOrder()) {
                const Value &v = args[idx].field(fn);
                if (!v.isEmpty()) s.field(fn) = v;
            }
            ++idx;
        }
    }
    for (keel::usize i = idx; i + 1 < args.size(); i += 2) {
        if (!args[i].isChar() && !args[i].isString()) {
            throw Error("optimset: option name must be a string",
                        0, 0, "optimset", "", "numkit:optimset:badArg");
        }
        s.field(args[i].toString()) = args[i + 1];
    }
    return s;
}

Value optimget(const Value &opts, const Value &name, const Value &default_v, keel::Allocator *mr)
{
    (void)mr;
    const keel::String key = name.toString();
    if (opts.isStruct()) {
        if (opts.hasField(key)) {
            const Value &v = opts.field(key);
            if (!v.isEmpty()) return v;
        }
        for (const auto &fn : opts.fieldNamesInOrder()) {
            if (fn.equals_ignore_ascii_case(key.as_ref())) {
                const Value &v = opts.field(fn);
                if (!v.isEmpty()) return v;
            }
        }
    }
    return default_v.isUnset() ? Value::Empty : default_v;
}

Value optimoptions(const Value &solver, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value st = Value::structure(mr);
    if (solver.isChar() || solver.isString()) {
        st.field("SolverName") = Value::fromString(solver.toString(), mr);
    }
    for (keel::usize i = 0; i + 1 < opts.size(); i += 2) {
        if (opts[i].isChar() || opts[i].isString()) {
            st.field(opts[i].toString()) = opts[i + 1];
        }
    }
    return st;
}

} // namespace numkit::optim
