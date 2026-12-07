#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/optim.hpp>
#include <numkit/value/argcheck.hpp>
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

    argcheck::ArgParser parser(args, "optimset", 1u);
    bool firstStruct = true;
    parser.consumeLeadingStructs([&](const Value &src) {
        s.mergeStructFields(src, /*skipEmpty=*/!firstStruct);
        firstStruct = false;
    });
    parser.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        s.field(key) = val;
    }, "badArg");
    return s;
}

Value optimget(const Value &opts, const Value &name, const Value &default_v, keel::Allocator *mr)
{
    (void)mr;
    const keel::String key = name.toString();
    if (const Value *v = opts.tryFieldIgnoreCase(key.as_ref())) {
        if (!v->isEmpty()) return *v;
    }
    return default_v.isUnset() ? Value::Empty : default_v;
}

Value optimoptions(const Value &solver, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value st = Value::structure(mr);
    if (solver.isChar() || solver.isString()) {
        st.field("SolverName") = Value::fromString(solver.toString(), mr);
    }
    argcheck::ArgParser parser(opts, "optimoptions", 2u);
    parser.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
        st.field(key) = val;
    });
    return st;
}

} // namespace numkit::optim
