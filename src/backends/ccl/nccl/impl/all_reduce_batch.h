#ifndef INFINI_CCL_BACKENDS_CCL_NCCL_IMPL_ALL_REDUCE_BATCH_H_
#define INFINI_CCL_BACKENDS_CCL_NCCL_IMPL_ALL_REDUCE_BATCH_H_

#include "backends/ccl/common/impl/all_reduce_batch.h"
#if defined(INFINICCL_ENABLE_HYGON_PROFILING)
#include <infini/rt/profiling.h>
#endif

namespace infini::ccl {

template <Device::Type device>
class AllReduceBatchImpl<BackendType::kNccl, device>
    : public CclAllReduceBatchImpl<BackendType::kNccl, device> {};

#if defined(INFINICCL_ENABLE_HYGON_PROFILING)
template <>
class AllReduceBatchImpl<BackendType::kNccl, Device::Type::kHygon>
    : public CclAllReduceBatchImpl<BackendType::kNccl, Device::Type::kHygon> {
 public:
  static ReturnStatus Apply(const void *const *send_buffs, void *const *recv_buffs,
                            const size_t *counts, size_t num_ops,
                            DataType data_type, ReductionOpType op,
                            Communicator *comm, void *stream) {
    namespace prof = ::infini::rt::profiling;
    prof::Span span(prof::Operation::kAllReduceBatch, comm, stream, num_ops,
                    comm ? comm->rank() : -1);
    using Base = CclAllReduceBatchImpl<BackendType::kNccl, Device::Type::kHygon>;
    const auto status = Base::Apply(send_buffs, recv_buffs, counts, num_ops, data_type, op, comm, stream);
    span.SetStatus(static_cast<int>(status));
    return status;
  }
};
#endif

template <>
struct BackendEnabled<AllReduceBatch, BackendType::kNccl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_NCCL_IMPL_ALL_REDUCE_BATCH_H_
