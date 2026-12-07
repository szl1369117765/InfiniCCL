#ifndef INFINI_CCL_BACKENDS_CCL_NCCL_IMPL_ALL_REDUCE_H_
#define INFINI_CCL_BACKENDS_CCL_NCCL_IMPL_ALL_REDUCE_H_

#include "backends/ccl/common/impl/all_reduce.h"
#if defined(INFINICCL_ENABLE_HYGON_PROFILING)
#include <infini/rt/profiling.h>
#endif

namespace infini::ccl {

template <Device::Type device>
class AllReduceImpl<BackendType::kNccl, device>
    : public CclAllReduceImpl<BackendType::kNccl, device> {};

#if defined(INFINICCL_ENABLE_HYGON_PROFILING)
template <>
class AllReduceImpl<BackendType::kNccl, Device::Type::kHygon>
    : public CclAllReduceImpl<BackendType::kNccl, Device::Type::kHygon> {
 public:
  static ReturnStatus Apply(const void *send_buff, void *recv_buff, size_t count,
                            DataType data_type, ReductionOpType op,
                            Communicator *comm, void *stream) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kAllReduce, comm, stream, count,
                    comm ? comm->rank() : -1);
    using Base = CclAllReduceImpl<BackendType::kNccl, Device::Type::kHygon>;
    const auto status = Base::Apply(send_buff, recv_buff, count, data_type, op, comm, stream);
    span.SetStatus(static_cast<int>(status));
    return status;
  }
};
#endif

template <>
struct BackendEnabled<AllReduce, BackendType::kNccl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_NCCL_IMPL_ALL_REDUCE_H_
