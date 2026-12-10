// CORTEX — pybind11 bindings for the native engine.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "cortex/memory.h"
#include "cortex/ops.h"
#include "cortex/tensor.h"

namespace py = pybind11;
using namespace cortex;

namespace {

ShapeVec to_shape(const std::vector<std::int64_t>& v) { return ShapeVec(v.begin(), v.end()); }

TensorPtr tensor_from_numpy(const py::array& array, bool requires_grad, bool copy) {
  py::buffer_info info = array.request();
  if (info.itemsize != 4 && info.itemsize != 8) {
    throw std::invalid_argument("cortex: only float32 and float64 numpy arrays are supported");
  }
  if (!(info.format == "f" || info.format == "d")) {
    throw std::invalid_argument("cortex: numpy array must be float32 or float64 (got " + info.format + ")");
  }
  ShapeVec shape;
  for (auto d : info.shape) shape.push_back(static_cast<std::int64_t>(d));
  DType dt = info.itemsize == 4 ? DType::Float32 : DType::Float64;
  auto tensor = Tensor::empty(shape, dt, requires_grad);
  auto* dst = static_cast<char*>(tensor->raw_data());
  const auto* src = static_cast<const char*>(info.ptr);
  // numpy arrays may be strided; copy element by element in C order.
  std::vector<std::int64_t> strides(info.ndim);
  for (int i = 0; i < info.ndim; ++i) strides[static_cast<std::size_t>(i)] = info.strides[static_cast<std::size_t>(i)];
  const std::int64_t n = tensor->numel();
  std::vector<std::int64_t> idx(shape.size(), 0);
  std::int64_t so = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    std::memcpy(dst + i * info.itemsize, src + so, static_cast<std::size_t>(info.itemsize));
    for (std::int64_t d = static_cast<std::int64_t>(shape.size()) - 1; d >= 0; --d) {
      const auto u = static_cast<std::size_t>(d);
      idx[u] += 1;
      so += strides[u];
      if (idx[u] < shape[u]) break;
      so -= strides[u] * shape[u];
      idx[u] = 0;
    }
  }
  (void)copy;
  return tensor;
}

py::array tensor_to_numpy(const TensorPtr& t) {
  auto dense = t->contiguous();
  std::vector<py::ssize_t> shape;
  for (auto d : dense->shape()) shape.push_back(static_cast<py::ssize_t>(d));
  if (dense->dtype() == DType::Float32) {
    py::array_t<float> out(shape);
    std::memcpy(out.mutable_data(), dense->raw_data(), dense->nbytes());
    return std::move(out);
  }
  py::array_t<double> out(shape);
  std::memcpy(out.mutable_data(), dense->raw_data(), dense->nbytes());
  return std::move(out);
}

std::string dtype_str(const TensorPtr& t) { return dtype_name(t->dtype()); }

}  // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "CORTEX native engine (tensor, autograd, kernels)";

  m.attr("__version__") = "0.1.0";

  py::enum_<DType>(m, "DType")
      .value("Float32", DType::Float32)
      .value("Float64", DType::Float64);

  py::class_<Tensor, TensorPtr>(m, "Tensor")
      .def_property_readonly("shape", [](const TensorPtr& t) { return t->shape(); })
      .def_property_readonly("strides", [](const TensorPtr& t) { return t->strides(); })
      .def_property_readonly("ndim", [](const TensorPtr& t) { return t->ndim(); })
      .def_property_readonly("numel", [](const TensorPtr& t) { return t->numel(); })
      .def_property_readonly("dtype", [](const TensorPtr& t) { return dtype_str(t); })
      .def_property_readonly("is_contiguous", [](const TensorPtr& t) { return t->is_contiguous(); })
      .def_property_readonly("is_view", [](const TensorPtr& t) { return t->is_view(); })
      .def_property_readonly("storage_bytes", [](const TensorPtr& t) {
        return static_cast<std::int64_t>(t->storage()->nbytes());
      })
      .def_property("requires_grad", &Tensor::requires_grad, &Tensor::set_requires_grad)
      .def_property_readonly("grad", [](const TensorPtr& t) { return t->grad(); })
      .def_property_readonly("has_grad", &Tensor::has_grad)
      .def_property_readonly("is_leaf", &Tensor::is_leaf)
      .def_property_readonly("grad_fn", [](const TensorPtr& t) -> py::object {
        if (!t->grad_fn()) return py::none();
        return py::str(t->grad_fn()->op_name());
      })
      .def("size", [](const TensorPtr& t, std::int64_t dim) { return t->size(dim); }, py::arg("dim"))
      .def("item", &Tensor::item)
      .def("zero_grad", &Tensor::zero_grad)
      .def("detach", &Tensor::detach)
      .def("clone", &Tensor::clone)
      .def("contiguous", &Tensor::contiguous)
      .def("reshape", [](const TensorPtr& t, const std::vector<std::int64_t>& shape) {
        return t->reshape(to_shape(shape));
      }, py::arg("shape"))
      .def("flatten", &Tensor::flatten)
      .def("squeeze", &Tensor::squeeze, py::arg("dim"))
      .def("unsqueeze", &Tensor::unsqueeze, py::arg("dim"))
      .def("transpose", &Tensor::transpose, py::arg("dim0"), py::arg("dim1"))
      .def("permute", [](const TensorPtr& t, const std::vector<std::int64_t>& order) {
        return t->permute(to_shape(order));
      }, py::arg("order"))
      .def("narrow", &Tensor::narrow, py::arg("dim"), py::arg("start"), py::arg("length"))
      .def("index_select", [](const TensorPtr& t, const std::vector<std::int64_t>& idx) {
        return index_select(t, idx);
      }, py::arg("indices"))
      .def("slice", &Tensor::slice_rows, py::arg("start"), py::arg("stop"))
      .def("to_numpy", &tensor_to_numpy)
      .def("tolist", [](const TensorPtr& t) { return tensor_to_numpy(t).attr("tolist")(); })
      .def("to_double", [](const TensorPtr& t) {
        auto c = t->contiguous();
        return c->dtype() == DType::Float64 ? c : c->to(DType::Float64);
      })
      .def("to_float", [](const TensorPtr& t) {
        auto c = t->contiguous();
        return c->dtype() == DType::Float32 ? c : c->to(DType::Float32);
      })
      .def("backward", py::overload_cast<>(&Tensor::backward))
      .def("backward", py::overload_cast<const TensorPtr&>(&Tensor::backward), py::arg("gradient"))
      .def("__len__", [](const TensorPtr& t) { return t->ndim() == 0 ? 0 : t->size(0); })
      .def("__getitem__", [](const TensorPtr& t, py::object key) -> TensorPtr {
        if (py::isinstance<py::list>(key) || py::isinstance<py::array>(key)) {
          return index_select(t, key.cast<std::vector<std::int64_t>>());
        }
        if (py::isinstance<py::int_>(key)) {
          auto i = key.cast<std::int64_t>();
          if (i < 0) i += t->size(0);
          if (i < 0 || i >= t->size(0)) throw py::index_error("cortex: index out of range");
          return t->narrow(0, i, 1)->squeeze(0);
        }
        if (py::isinstance<py::slice>(key)) {
          py::slice s = key.cast<py::slice>();
          py::ssize_t start = 0, stop = 0, step = 1, length = 0;
          if (!s.compute(static_cast<py::ssize_t>(t->size(0)), &start, &stop, &step, &length)) {
            throw py::index_error("cortex: bad slice");
          }
          if (step != 1) throw py::index_error("cortex: only unit-step slices are supported");
          return t->slice_rows(start, stop);
        }
        if (py::isinstance<py::tuple>(key)) {
          py::tuple tuple = key.cast<py::tuple>();
          TensorPtr out = t;
          for (std::size_t d = 0; d < tuple.size(); ++d) {
            if (d >= static_cast<std::size_t>(out->ndim())) throw py::index_error("cortex: too many indices");
            auto item = tuple[d].cast<std::int64_t>();
            if (item < 0) item += out->size(static_cast<std::int64_t>(d));
            out = out->narrow(static_cast<std::int64_t>(d), item, 1);
          }
          return out->reshape(ShapeVec(out->shape().begin(), out->shape().end() - static_cast<long>(tuple.size())));
        }
        throw py::index_error("cortex: unsupported index type");
      })
      .def("copy_", &Tensor::copy_from, py::arg("src"))
      .def("fill_", &Tensor::fill_, py::arg("value"))
      .def("mul_", &Tensor::mul_, py::arg("factor"))
      .def("add_", [](const TensorPtr& a, const TensorPtr& b, double alpha) { a->add_scaled_(b, alpha); return a; },
           py::arg("other"), py::arg("alpha") = 1.0)
      .def("__add__", [](const TensorPtr& a, double v) { return add_scalar(a, v); }, py::is_operator())
      .def("__radd__", [](const TensorPtr& a, double v) { return add_scalar(a, v); }, py::is_operator())
      .def("__sub__", [](const TensorPtr& a, double v) { return sub_scalar(a, v); }, py::is_operator())
      .def("__rsub__", [](const TensorPtr& a, double v) { return rsub_scalar(a, v); }, py::is_operator())
      .def("__mul__", [](const TensorPtr& a, double v) { return mul_scalar(a, v); }, py::is_operator())
      .def("__rmul__", [](const TensorPtr& a, double v) { return mul_scalar(a, v); }, py::is_operator())
      .def("__truediv__", [](const TensorPtr& a, double v) { return mul_scalar(a, 1.0 / v); }, py::is_operator())
      .def("__rtruediv__", [](const TensorPtr& a, double v) {
        return div(Tensor::full(a->shape(), v, a->dtype()), a);
      }, py::is_operator())
      .def("__pow__", [](const TensorPtr& a, double v) { return pow_scalar(a, v); }, py::is_operator())
      .def("__add__", [](const TensorPtr& a, const TensorPtr& b) { return add(a, b); }, py::is_operator())
      .def("__radd__", [](const TensorPtr& a, const TensorPtr& b) { return add(a, b); }, py::is_operator())
      .def("__sub__", [](const TensorPtr& a, const TensorPtr& b) { return sub(a, b); }, py::is_operator())
      .def("__rsub__", [](const TensorPtr& a, const TensorPtr& b) { return sub(a, b); }, py::is_operator())
      .def("__mul__", [](const TensorPtr& a, const TensorPtr& b) { return mul(a, b); }, py::is_operator())
      .def("__rmul__", [](const TensorPtr& a, const TensorPtr& b) { return mul(a, b); }, py::is_operator())
      .def("__truediv__", [](const TensorPtr& a, const TensorPtr& b) { return div(a, b); }, py::is_operator())
      .def("__neg__", [](const TensorPtr& a) { return neg(a); }, py::is_operator())
      .def("__repr__", &Tensor::describe);

  m.def("zeros", [](const std::vector<std::int64_t>& shape, const std::string& dtype, bool requires_grad) {
    return Tensor::zeros(to_shape(shape), dtype == "float64" ? DType::Float64 : DType::Float32, requires_grad);
  }, py::arg("shape"), py::arg("dtype") = "float32", py::arg("requires_grad") = false);

  m.def("ones", [](const std::vector<std::int64_t>& shape, const std::string& dtype, bool requires_grad) {
    return Tensor::ones(to_shape(shape), dtype == "float64" ? DType::Float64 : DType::Float32, requires_grad);
  }, py::arg("shape"), py::arg("dtype") = "float32", py::arg("requires_grad") = false);

  m.def("full", [](const std::vector<std::int64_t>& shape, double value, const std::string& dtype, bool requires_grad) {
    return Tensor::full(to_shape(shape), value, dtype == "float64" ? DType::Float64 : DType::Float32, requires_grad);
  }, py::arg("shape"), py::arg("value"), py::arg("dtype") = "float32", py::arg("requires_grad") = false);

  m.def("arange", [](std::int64_t n) { return Tensor::arange(n); }, py::arg("n"));

  m.def("from_numpy", [](const py::array& array, bool requires_grad) {
    return tensor_from_numpy(array, requires_grad, true);
  }, py::arg("array"), py::arg("requires_grad") = false);

  // Explicit lambdas: the unqualified C names (exp, log, sqrt, div) would make
  // a plain function-pointer conversion ambiguous.
  m.def("add", [](const TensorPtr& a, const TensorPtr& b) { return cortex::add(a, b); });
  m.def("sub", [](const TensorPtr& a, const TensorPtr& b) { return cortex::sub(a, b); });
  m.def("mul", [](const TensorPtr& a, const TensorPtr& b) { return cortex::mul(a, b); });
  m.def("div", [](const TensorPtr& a, const TensorPtr& b) { return cortex::div(a, b); });
  m.def("add_scalar", [](const TensorPtr& a, double v) { return cortex::add_scalar(a, v); });
  m.def("sub_scalar", [](const TensorPtr& a, double v) { return cortex::sub_scalar(a, v); });
  m.def("rsub_scalar", [](const TensorPtr& a, double v) { return cortex::rsub_scalar(a, v); });
  m.def("mul_scalar", [](const TensorPtr& a, double v) { return cortex::mul_scalar(a, v); });
  m.def("pow", [](const TensorPtr& a, double p) { return cortex::pow_scalar(a, p); });
  m.def("neg", [](const TensorPtr& a) { return cortex::neg(a); });
  m.def("exp", [](const TensorPtr& a) { return cortex::exp(a); });
  m.def("log", [](const TensorPtr& a) { return cortex::log(a); });
  m.def("sqrt", [](const TensorPtr& a) { return cortex::sqrt(a); });
  m.def("relu", [](const TensorPtr& a) { return cortex::relu(a); });
  m.def("gelu", [](const TensorPtr& a) { return cortex::gelu(a); });
  m.def("sigmoid", [](const TensorPtr& a) { return cortex::sigmoid(a); });
  m.def("tanh", [](const TensorPtr& a) { return cortex::tanh_op(a); });
  m.def("matmul", [](const TensorPtr& a, const TensorPtr& b) { return cortex::matmul(a, b); });
  m.def("batched_matmul",
        [](const TensorPtr& a, const TensorPtr& b) { return cortex::batched_matmul(a, b); });
  m.def("sum", [](const TensorPtr& t) { return sum(t); });
  m.def("sum", [](const TensorPtr& t, std::int64_t dim, bool keepdim) { return sum(t, dim, keepdim); },
        py::arg("tensor"), py::arg("dim"), py::arg("keepdim") = false);
  m.def("mean", [](const TensorPtr& t) { return mean(t); });
  m.def("mean", [](const TensorPtr& t, std::int64_t dim, bool keepdim) { return mean(t, dim, keepdim); },
        py::arg("tensor"), py::arg("dim"), py::arg("keepdim") = false);
  m.def("variance", &variance, py::arg("tensor"), py::arg("dim"), py::arg("keepdim") = false);
  m.def("max_value", &max_value);
  m.def("softmax", &softmax, py::arg("tensor"), py::arg("dim") = -1);
  m.def("log_softmax", &log_softmax, py::arg("tensor"), py::arg("dim") = -1);
  m.def("layer_norm", &layer_norm, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("eps") = 1e-5);
  m.def("cross_entropy", &cross_entropy, py::arg("logits"), py::arg("targets"));
  m.def("embedding", &embedding, py::arg("weight"), py::arg("indices"));
  m.def("conv2d", [](const TensorPtr& x, const TensorPtr& w, py::object bias, std::int64_t stride,
                     std::int64_t padding) {
    if (bias.is_none()) return conv2d(x, w, nullptr, stride, padding);
    TensorPtr b = bias.cast<TensorPtr>();
    return conv2d(x, w, &b, stride, padding);
  }, py::arg("x"), py::arg("weight"), py::arg("bias") = py::none(), py::arg("stride") = 1,
     py::arg("padding") = 0);
  m.def("argmax_rows", &argmax_rows);
  m.def("to_doubles", &to_doubles);

  // Autograd graph snapshot for CORTEX Studio. Walks the recorded graph and
  // reports real nodes and edges, not a drawing of the expected architecture.
  m.def("autograd_graph", [](const TensorPtr& root) {
    py::dict out;
    py::list nodes;
    py::list edges;
    std::unordered_map<Tensor*, int> ids;
    int next_id = 0;
    auto make_node = [](int id, const std::string& op, const ShapeVec& shape, bool leaf) {
      py::dict entry;
      entry["id"] = id;
      entry["op"] = op;
      entry["shape"] = shape;
      entry["leaf"] = leaf;
      return entry;
    };
    std::vector<Tensor*> stack{root.get()};
    ids[root.get()] = next_id++;
    nodes.append(make_node(ids[root.get()], "output", root->shape(), root->is_leaf()));
    while (!stack.empty()) {
      Tensor* current = stack.back();
      stack.pop_back();
      GradNode* node = current->grad_fn();
      if (node == nullptr) continue;
      for (auto& input : node->inputs) {
        if (!ids.count(input.get())) {
          ids[input.get()] = next_id++;
          nodes.append(make_node(ids[input.get()], input->is_leaf() ? "parameter" : node->op_name(),
                                 input->shape(), input->is_leaf()));
          stack.push_back(input.get());
        }
        py::dict edge;
        edge["from"] = ids[input.get()];
        edge["to"] = ids[current];
        edges.append(edge);
      }
    }
    out["nodes"] = nodes;
    out["edges"] = edges;
    return out;
  }, py::arg("tensor"));

  m.def("set_num_threads", &set_num_threads, py::arg("n"));
  m.def("num_threads", &num_threads);
  m.def("hardware_threads", &hardware_threads);
  m.def("set_autograd_enabled", &set_autograd_enabled, py::arg("enabled"));
  m.def("autograd_enabled", &autograd_enabled);
  m.def("graph_node_count", &graph_node_count);
  m.def("memory_stats", []() {
    MemoryStats s = cortex::memory_stats();
    py::dict d;
    d["allocated_bytes"] = s.allocated_bytes;
    d["peak_bytes"] = s.peak_bytes;
    d["live_buffers"] = s.live_buffers;
    return d;
  });
  m.def("reset_peak_memory", &reset_peak_memory);
}
