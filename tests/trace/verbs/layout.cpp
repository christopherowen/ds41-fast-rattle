// Prints where everything in the library's structs is, and what its numbers and the types of its functions are.
// `layout.sh` compares what this prints with our own header and with the real one.
#include <infiniband/verbs.h>

#include <cstddef>
#include <cstdio>
#include <typeinfo>

#define AT(type, field) printf(#type "." #field " %zu %zu\n", offsetof(type, field), sizeof(((type*)nullptr)->field));
#define SIZE(type) printf(#type " %zu\n", sizeof(type));
#define NUMBER(name) printf(#name " %d\n", int(name));
#define CALL(call) printf(#call " %s\n", typeid(decltype(&(call))).name());

int main() {
    AT(ibv_context, device) AT(ibv_context, ops.poll_cq) AT(ibv_context, ops.req_notify_cq)
    AT(ibv_context, ops.post_send) AT(ibv_context, ops.post_recv) AT(ibv_context, async_fd)
    AT(ibv_context, num_comp_vectors) SIZE(ibv_context)
    AT(ibv_pd, context) AT(ibv_mr, context) AT(ibv_mr, pd) AT(ibv_mr, addr) AT(ibv_mr, length) AT(ibv_mr, handle)
    AT(ibv_mr, lkey) AT(ibv_mr, rkey) AT(ibv_comp_channel, context) AT(ibv_comp_channel, fd) AT(ibv_cq, context)
    AT(ibv_cq, channel) AT(ibv_cq, cq_context) AT(ibv_qp, context) AT(ibv_qp, qp_context) AT(ibv_qp, pd)
    AT(ibv_qp, send_cq) AT(ibv_qp, recv_cq) AT(ibv_qp, srq) AT(ibv_qp, handle) AT(ibv_qp, qp_num) AT(ibv_qp, state)
    AT(ibv_qp, qp_type) AT(ibv_wc, wr_id) AT(ibv_wc, status) AT(ibv_wc, opcode) AT(ibv_wc, vendor_err)
    AT(ibv_wc, byte_len) AT(ibv_wc, imm_data) AT(ibv_wc, qp_num) AT(ibv_wc, src_qp) AT(ibv_wc, wc_flags) SIZE(ibv_wc)
    AT(ibv_sge, addr) AT(ibv_sge, length) AT(ibv_sge, lkey) SIZE(ibv_sge)
    AT(ibv_send_wr, wr_id) AT(ibv_send_wr, next) AT(ibv_send_wr, sg_list) AT(ibv_send_wr, num_sge)
    AT(ibv_send_wr, opcode) AT(ibv_send_wr, send_flags) AT(ibv_send_wr, imm_data) AT(ibv_send_wr, wr.rdma.remote_addr)
    AT(ibv_send_wr, wr.rdma.rkey) SIZE(ibv_send_wr)
    AT(ibv_recv_wr, wr_id) AT(ibv_recv_wr, next) AT(ibv_recv_wr, sg_list) AT(ibv_recv_wr, num_sge) SIZE(ibv_recv_wr)
    AT(ibv_qp_init_attr, qp_context) AT(ibv_qp_init_attr, send_cq) AT(ibv_qp_init_attr, recv_cq)
    AT(ibv_qp_init_attr, srq) AT(ibv_qp_init_attr, cap.max_send_wr) AT(ibv_qp_init_attr, cap.max_recv_wr)
    AT(ibv_qp_init_attr, cap.max_send_sge) AT(ibv_qp_init_attr, cap.max_recv_sge)
    AT(ibv_qp_init_attr, cap.max_inline_data) AT(ibv_qp_init_attr, qp_type) AT(ibv_qp_init_attr, sq_sig_all)
    SIZE(ibv_qp_init_attr)
    AT(ibv_qp_attr, qp_state) AT(ibv_qp_attr, cur_qp_state) AT(ibv_qp_attr, path_mtu) AT(ibv_qp_attr, path_mig_state)
    AT(ibv_qp_attr, qkey) AT(ibv_qp_attr, rq_psn) AT(ibv_qp_attr, sq_psn) AT(ibv_qp_attr, dest_qp_num)
    AT(ibv_qp_attr, qp_access_flags) AT(ibv_qp_attr, cap) AT(ibv_qp_attr, ah_attr) AT(ibv_qp_attr, ah_attr.grh.dgid)
    AT(ibv_qp_attr, ah_attr.grh.flow_label) AT(ibv_qp_attr, ah_attr.grh.sgid_index)
    AT(ibv_qp_attr, ah_attr.grh.hop_limit) AT(ibv_qp_attr, ah_attr.grh.traffic_class) AT(ibv_qp_attr, ah_attr.dlid)
    AT(ibv_qp_attr, ah_attr.sl) AT(ibv_qp_attr, ah_attr.src_path_bits) AT(ibv_qp_attr, ah_attr.static_rate)
    AT(ibv_qp_attr, ah_attr.is_global) AT(ibv_qp_attr, ah_attr.port_num) AT(ibv_qp_attr, alt_ah_attr)
    AT(ibv_qp_attr, pkey_index) AT(ibv_qp_attr, alt_pkey_index) AT(ibv_qp_attr, en_sqd_async_notify)
    AT(ibv_qp_attr, sq_draining) AT(ibv_qp_attr, max_rd_atomic) AT(ibv_qp_attr, max_dest_rd_atomic)
    AT(ibv_qp_attr, min_rnr_timer) AT(ibv_qp_attr, port_num) AT(ibv_qp_attr, timeout) AT(ibv_qp_attr, retry_cnt)
    AT(ibv_qp_attr, rnr_retry) AT(ibv_qp_attr, alt_port_num) AT(ibv_qp_attr, alt_timeout) AT(ibv_qp_attr, rate_limit)
    SIZE(ibv_qp_attr)
    AT(ibv_gid, raw) SIZE(ibv_gid)
    NUMBER(IBV_ACCESS_LOCAL_WRITE) NUMBER(IBV_ACCESS_REMOTE_WRITE) NUMBER(IBV_MTU_1024) NUMBER(IBV_QPT_RC)
    NUMBER(IBV_QPS_INIT) NUMBER(IBV_QPS_RTR) NUMBER(IBV_QPS_RTS) NUMBER(IBV_QPS_ERR) NUMBER(IBV_MIG_MIGRATED)
    NUMBER(IBV_QP_STATE) NUMBER(IBV_QP_ACCESS_FLAGS) NUMBER(IBV_QP_PKEY_INDEX) NUMBER(IBV_QP_PORT) NUMBER(IBV_QP_AV)
    NUMBER(IBV_QP_PATH_MTU) NUMBER(IBV_QP_TIMEOUT) NUMBER(IBV_QP_RETRY_CNT) NUMBER(IBV_QP_RNR_RETRY)
    NUMBER(IBV_QP_RQ_PSN) NUMBER(IBV_QP_MAX_QP_RD_ATOMIC) NUMBER(IBV_QP_MIN_RNR_TIMER) NUMBER(IBV_QP_SQ_PSN)
    NUMBER(IBV_QP_MAX_DEST_RD_ATOMIC) NUMBER(IBV_QP_DEST_QPN) NUMBER(IBV_WR_RDMA_WRITE)
    NUMBER(IBV_WR_RDMA_WRITE_WITH_IMM) NUMBER(IBV_WR_SEND) NUMBER(IBV_SEND_SIGNALED) NUMBER(IBV_SEND_INLINE)
    NUMBER(IBV_WC_SUCCESS) NUMBER(IBV_WC_WR_FLUSH_ERR) NUMBER(IBV_WC_REM_ACCESS_ERR) NUMBER(IBV_WC_RETRY_EXC_ERR)
    NUMBER(IBV_WC_RDMA_WRITE) NUMBER(IBV_WC_RECV) NUMBER(IBV_WC_RECV_RDMA_WITH_IMM) NUMBER(IBV_WC_WITH_IMM)
    CALL(ibv_get_device_list) CALL(ibv_free_device_list) CALL(ibv_get_device_name) CALL(ibv_open_device)
    CALL(ibv_close_device) CALL(ibv_query_gid) CALL(ibv_alloc_pd) CALL(ibv_dealloc_pd) CALL(ibv_reg_mr)
    CALL(ibv_dereg_mr) CALL(ibv_create_comp_channel) CALL(ibv_destroy_comp_channel) CALL(ibv_create_cq)
    CALL(ibv_destroy_cq) CALL(ibv_get_cq_event) CALL(ibv_ack_cq_events) CALL(ibv_create_qp) CALL(ibv_modify_qp)
    CALL(ibv_destroy_qp)
}
