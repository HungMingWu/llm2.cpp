module;
#include <algorithm>
#include <cstddef>
#include <exception>
#include <mdspan>
#include <type_traits>
#include <utility>
#include <stdexec/execution.hpp>
#include <exec/lifetime.hpp>
#include <exec/variant_sender.hpp>

export module ops:gemm_fpx;
import hybrid_executor;
import tensor;
import gemma_support;

namespace gemm_fpx_detail {
namespace ex = STDEXEC;
using std::size_t;

/* Pack one complete panel as [panel, k, row within panel]. */
template <class T, class LayoutPolicy>
void
pack_panel_fpx(
  std::mdspan<float, std::dims<3>> packed,
  std::mdspan<const T, std::dims<2>, LayoutPolicy> mat,
  size_t p
) noexcept
{
  const size_t rows = packed.extent(2);
  for (size_t r = 0; r < rows; r++)
    for (size_t l = 0; l < mat.extent(1); l++)
      packed[p, l, r] = (float)mat[p * rows + r, l];
}

template <class T, class LayoutPolicy>
void
pack_all_fpx(
  std::mdspan<float, std::dims<3>> packed,
  std::mdspan<const T, std::dims<2>, LayoutPolicy> mat
)
{
  const size_t panels = mat.extent(0) / packed.extent(2);
  for (size_t p = 0; p < panels; p++)
    pack_panel_fpx(packed, mat, p);
}

/* Scalar GEMM for short prompts and remainder tiles. */
template <class T, class DstLayoutPolicy, class MatLayoutPolicy, class SrcLayoutPolicy>
ex::sender auto
gemm_fpx_scalar(
  cpu_backend::scheduler_type scheduler,
  std::mdspan<T, std::dims<2>, DstLayoutPolicy> dst,
  std::mdspan<const T, std::dims<2>, MatLayoutPolicy> mat,
  std::mdspan<const T, std::dims<2>, SrcLayoutPolicy> src
)
{
  return ex::schedule(scheduler)
    | ex::bulk_chunked(ex::par, dst.extent(1), [=](size_t begin, size_t end) noexcept {
        for (size_t j = begin; j < end; ++j)
        {
          for (size_t i = 0; i < dst.extent(0); ++i)
          {
            float sum = 0.0f;
            for (size_t l = 0; l < src.extent(1); l++)
              sum += (float)src[i, l] * (float)mat[j, l];
            dst[i, j] = (T)sum;
          }
        }
      });
}

/* Accumulate Ap.T @ Bp into an 8x8 tile. Both panels have shape (kc, 8). */
inline void
gemm_fpx_kernel_accum(
  std::mdspan<float, std::dims<2>, std::layout_stride> acc_ext,
  std::mdspan<const float, std::dims<2>> Bp,
  std::mdspan<const float, std::dims<2>> Ap
)
{
  float acc[64] = {0};

  for (size_t l = 0; l < Ap.extent(0); l++)
  {
    /*
     * Compute the outer product of Ap[l] and Bp[l], then accumulate into acc.
     *
     *    acc += a @ b.T (8x8):
     *
     *         b0   b1   b2   b3   b4   b5   b6   b7
     *      +-----------------------------------------+
     *  a0  | a0b0 a0b1 a0b2 a0b3 a0b4 a0b5 a0b6 a0b7 |
     *  a1  | a1b0 a1b1 a1b2 a1b3 a1b4 a1b5 a1b6 a1b7 |
     *  a2  | a2b0 a2b1 a2b2 a2b3 a2b4 a2b5 a2b6 a2b7 |
     *  a3  | a3b0 a3b1 a3b2 a3b3 a3b4 a3b5 a3b6 a3b7 |
     *  a4  | a4b0 a4b1 a4b2 a4b3 a4b4 a4b5 a4b6 a4b7 |
     *  a5  | a5b0 a5b1 a5b2 a5b3 a5b4 a5b5 a5b6 a5b7 |
     *  a6  | a6b0 a6b1 a6b2 a6b3 a6b4 a6b5 a6b6 a6b7 |
     *  a7  | a7b0 a7b1 a7b2 a7b3 a7b4 a7b5 a7b6 a7b7 |
     *      +-----------------------------------------+
     */

    // Such a shame that msvc generated absolutely no vectorization for this
    // kernel, even though I unrolled the entire loop like this

    // clang-format off
    float a0 = Ap[l, 0], a1 = Ap[l, 1], a2 = Ap[l, 2], a3 = Ap[l, 3];
    float a4 = Ap[l, 4], a5 = Ap[l, 5], a6 = Ap[l, 6], a7 = Ap[l, 7];
    float b0 = Bp[l, 0], b1 = Bp[l, 1], b2 = Bp[l, 2], b3 = Bp[l, 3];
    float b4 = Bp[l, 4], b5 = Bp[l, 5], b6 = Bp[l, 6], b7 = Bp[l, 7];

    acc[ 0] += a0*b0; acc[ 1] += a0*b1; acc[ 2] += a0*b2; acc[ 3] += a0*b3;
    acc[ 4] += a0*b4; acc[ 5] += a0*b5; acc[ 6] += a0*b6; acc[ 7] += a0*b7;
    acc[ 8] += a1*b0; acc[ 9] += a1*b1; acc[10] += a1*b2; acc[11] += a1*b3;
    acc[12] += a1*b4; acc[13] += a1*b5; acc[14] += a1*b6; acc[15] += a1*b7;
    acc[16] += a2*b0; acc[17] += a2*b1; acc[18] += a2*b2; acc[19] += a2*b3;
    acc[20] += a2*b4; acc[21] += a2*b5; acc[22] += a2*b6; acc[23] += a2*b7;
    acc[24] += a3*b0; acc[25] += a3*b1; acc[26] += a3*b2; acc[27] += a3*b3;
    acc[28] += a3*b4; acc[29] += a3*b5; acc[30] += a3*b6; acc[31] += a3*b7;
    acc[32] += a4*b0; acc[33] += a4*b1; acc[34] += a4*b2; acc[35] += a4*b3;
    acc[36] += a4*b4; acc[37] += a4*b5; acc[38] += a4*b6; acc[39] += a4*b7;
    acc[40] += a5*b0; acc[41] += a5*b1; acc[42] += a5*b2; acc[43] += a5*b3;
    acc[44] += a5*b4; acc[45] += a5*b5; acc[46] += a5*b6; acc[47] += a5*b7;
    acc[48] += a6*b0; acc[49] += a6*b1; acc[50] += a6*b2; acc[51] += a6*b3;
    acc[52] += a6*b4; acc[53] += a6*b5; acc[54] += a6*b6; acc[55] += a6*b7;
    acc[56] += a7*b0; acc[57] += a7*b1; acc[58] += a7*b2; acc[59] += a7*b3;
    acc[60] += a7*b4; acc[61] += a7*b5; acc[62] += a7*b6; acc[63] += a7*b7;
    // clang-format on
  }

  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++)
      acc_ext[i, j] += acc[i * 8 + j];
}

/* */
template <class T, class LayoutPolicy>
inline void
gemm_fpx_compute_row(
  std::mdspan<T, std::dims<2>, LayoutPolicy> dst,
  std::mdspan<const float, std::dims<3>> Ap_full,
  std::mdspan<const float, std::dims<3>> Bp_block,
  int                   m_rows,
  int                   ic,
  int                   nc,
  int                   k
)
{
  int mc = m_rows - ic;
  if (mc > GEMM_MC) mc = GEMM_MC;

  fixed_multiarray<float, 2> acc_buf(mc, nc);
  std::ranges::fill(acc_buf.span(), 0.0f);

  for (int pc = 0; pc < k; pc += GEMM_KC)
  {
    int kc = k - pc;
    if (kc > GEMM_KC) kc = GEMM_KC;

    const auto k_slice = std::pair{pc, pc + kc};
    for (int jb = 0; jb < nc; jb += 8)
    {
      auto Bp_panel = std::submdspan(Bp_block, jb / 8, k_slice, std::full_extent);
      for (int ib = 0; ib < mc; ib += 8)
      {
        auto Ap_panel = std::submdspan(Ap_full, (ic + ib) / 8, k_slice, std::full_extent);
        auto acc_tile = std::submdspan(acc_buf.view(), std::pair{ib, ib + 8},
                                      std::pair{jb, jb + 8});
        gemm_fpx_kernel_accum(acc_tile, Bp_panel, Ap_panel);
      }
    }
  }

  for (int r = 0; r < mc; r++)
    for (int c = 0; c < nc; c++)
      dst[ic + r, c] = (T)acc_buf[r, c];
}

/*
 * Cache-blocked compute core shared by the "pack everything up front" path
 * below: given an already-packed A panel covering `m_rows` rows (a
 * multiple of 8) x k, and an already-packed B panel covering this jc
 * column-block's `nc` columns (a multiple of 8) x k, compute the
 * corresponding (m_rows x nc) region of `dst`.
 *
 * Loop nest (classic BLIS-style blocking, minus the outermost jc level
 * which the caller already handles):
 *
 *   for ic in 0..m_rows step MC:  // keeps a small A slab hot
 *     zero a (mc x nc) fp32 accumulator
 *     for pc in 0..k step KC:     // keeps the working A/B slices
 *                                 // small enough for L1/L2
 *       for jb, ib: 8x8 micro-kernel accumulate
 *     flush accumulator -> dst (T), once
 *
 * Both views use [panel, k index, row within panel]. Only the first
 * nc / 8 panels of Bp_block are active in the final column block.
 */
template <class T, class LayoutPolicy>
void
gemm_fpx_compute_block(
  std::mdspan<T, std::dims<2>, LayoutPolicy> dst,
  std::mdspan<const float, std::dims<3>> Ap_full,
  std::mdspan<const float, std::dims<3>> Bp_block,
  int                   m_rows,
  int                   nc,
  int                   k
)
{
  int ic;

  for (ic = 0; ic < m_rows; ic += GEMM_MC)
  {
    gemm_fpx_compute_row(
      dst, Ap_full, Bp_block, m_rows, ic, nc, k
    );
  }

}

/**
 * fpx matrix-matrix multiply (NT)
 * fpx src (m, k) @ fpx mat.T (k, n) = fpx dst (m, n)
 */
template<class T>
ex::sender auto
gemm_fpx_blocked(
  cpu_backend::scheduler_type scheduler,
  std::mdspan<T, std::dims<2>> dst,
  std::mdspan<const T, std::dims<2>, std::layout_stride> mat,
  std::mdspan<const T, std::dims<2>, std::layout_stride> src
)
{
  return exec::lifetime([=](auto &scope) {
    auto token = scope.get_token();
    const int m = static_cast<int>(dst.extent(0));
    const int n = static_cast<int>(dst.extent(1));
    const int k = static_cast<int>(src.extent(1));
    const int m_full = (m / 8) * 8;
    const int n_full = (n / 8) * 8;
    const int panels = n_full > 0 ? m_full / 8 : 0;

    // Pass ownership through bulk so all panel writes finish before GEMM reads them.
    return ex::schedule(scheduler)
      | ex::then([=] { return fixed_multiarray<float, 3>(panels, k, 8); })
      | ex::bulk(ex::par, panels, [=](int p, fixed_multiarray<float, 3>& packed) noexcept {
          pack_panel_fpx(packed.view(), src, p);
        })
      | ex::then([=](fixed_multiarray<float, 3> Ap_full) {
          if (m_full > 0 && n_full > 0)
          {
            const int nc_cap = n_full < GEMM_NC ? n_full : GEMM_NC;
            fixed_multiarray<float, 3> Bp_block(nc_cap / 8, k, 8);

            /*
             * For both src and mat, group every 8 rows into a panel:
             *
             *  src (m x k)           mat (n x k)           dst (m x n)
             * +-------------+       +-------------+       +-------------+
             * | 8 rows (A0) |--+    | 8 rows (B0) |--+    |             |
             * +-------------+  |    +-------------+  |    |   ib x jb   |
             * | 8 rows (A1) |  |    | 8 rows (B1) |  |    |    tiles    |
             * +-------------+  |    +-------------+  |    |             |
             * | 8 rows (A2) |  |    | 8 rows (B2) |  |    |             |
             * +-------------+  |    +-------------+  |    |             |
             * |    ...      |  V    |    ...      |  V    |             |
             * +-------------+       +-------------+       +-------------+
             * (m_full rows)         (n_full rows)
             *
             * Then transpose all the panels to column-major:
             *
             * original:
             * Ra: [aa ab ac ad ae af ag ah ai aj ak al am an ao]
             * Rb: [ba bb bc bd be bf bg bh bi bj bk bl bm bn bo]
             * Rc: [ca cb cc cd ce cf cg ch ci cj ck cl cm cn co]
             * Rd: [da db dc dd de df dg dh di dj dk dl dm dn do]
             * Re: [ea eb ec ed ee ef eg eh ei ej ek el em en eo]
             * Rf: [fa fb fc fd fe ff fg fh fi fj fk fl fm fn fo]
             * Rg: [ga gb gc gd ge gf gg gh gi gj gk gl gm gn go]
             * Rh: [ha hb hc hd he hf hg hh hi hj hk hl hm hn ho]
             *
             * packed:
             * Ra: [aa ba ca da ea fa ga ha]
             * Rb: [ab bb cb db eb fb gb hb]
             * Rc: [ac bc cc dc ec fc gc hc]
             * Rd: [ad bd cd dd ed fd gd hd]
             * Re: [ae be ce de ee fe ge he]
             * Rf: [af bf cf df ef ff gf hf]
             * Rg: [ag bg cg dg eg fg gg hg]
             * Rh: [ah bh ch dh eh fh gh hh]
             * Ri: [ai bi ci di ei fi gi hi]
             * Rj: [aj bj cj dj ej fj gj hj]
             * Rk: [ak bk ck dk ek fk gk hk]
             * Rl: [al bl cl dl el fl gl hl]
             * Rm: [am bm cm dm em fm gm hm]
             * Rn: [an bn cn dn en fn gn hn]
             * Ro: [ao bo co do eo fo go ho]
             */

            for (int jc = 0; jc < n_full; jc += GEMM_NC)
            {
              int nc = n_full - jc;
              if (nc > GEMM_NC) nc = GEMM_NC;

              auto mat_block = std::submdspan(mat, std::pair{jc, jc + nc}, std::full_extent);
              pack_all_fpx(Bp_block.view(), mat_block);

              auto dst_block = std::submdspan(dst, std::full_extent, std::pair{jc, jc + nc});
              gemm_fpx_compute_block(dst_block, Ap_full.view(), Bp_block.view(), m_full, nc, k);
            }
          }

          // Remainder: leftover rows (full width) + leftover columns (remaining
          // height only, so the (m_full:m, n_full:n) corner isn't done twice)
          auto spawn_remainder = [&](auto out, auto weights, auto input) {
            if (out.empty()) return;
            auto work = gemm_fpx_scalar(scheduler, out, weights, input)
              | ex::upon_error([](auto) noexcept { std::terminate(); });
            ex::spawn(std::move(work), token);
          };
          if (m_full < m)
          {
            spawn_remainder(
              std::submdspan(dst, std::pair{m_full, m}, std::full_extent), mat,
              std::submdspan(src, std::pair{m_full, m}, std::full_extent)
            );
          }
          if (n_full < n && m_full > 0)
          {
            spawn_remainder(
              std::submdspan(dst, std::pair{0, m_full}, std::pair{n_full, n}),
              std::submdspan(mat, std::pair{n_full, n}, std::full_extent),
              std::submdspan(src, std::pair{0, m_full}, std::full_extent)
            );
          }
        });
  }, scope_object{});
}

} // namespace gemm_fpx_detail

export {

// dst[m,n] = src[m,k] @ mat[n,k].T. All views are borrowed until completion.
template<class T, class Weight = T, class Src = T>
struct gemm_fpx_op {
  std::mdspan<T, std::dims<2>> dst;
  std::mdspan<const Weight, std::dims<2>, std::layout_stride> mat;
  std::mdspan<const Src, std::dims<2>, std::layout_stride> src;
};

template<fpx_element T>
STDEXEC::sender auto execute_on(const cpu_backend& backend, gemm_fpx_op<T> op) {
  using namespace gemm_fpx_detail;
  auto scheduler = backend.scheduler;
  auto [dst, mat, src] = op;
  using Sender = exec::variant_sender<
    decltype(gemm_fpx_scalar(scheduler, dst, mat, src)),
    decltype(gemm_fpx_blocked(scheduler, dst, mat, src))>;
  if (dst.extent(0) < 8)
    return Sender{gemm_fpx_scalar(scheduler, dst, mat, src)};
  return Sender{gemm_fpx_blocked(scheduler, dst, mat, src)};
}

#ifdef GEMMA_ENABLE_CUDA
template<fpx_element T>
STDEXEC::sender auto execute_on(const cuda_backend& backend, gemm_fpx_op<T> op) {
  return STDEXEC::schedule(backend.scheduler) | STDEXEC::then([&backend, op] {
    backend.gemm(op.dst, op.mat, op.src);
  });
}
#endif

template<fpx_element T>
STDEXEC::sender auto gemm_fpx(hybrid_executor executor,
    std::mdspan<T, std::dims<2>> dst,
    std::mdspan<const std::type_identity_t<T>, std::dims<2>, std::layout_stride> mat,
    std::mdspan<const std::type_identity_t<T>, std::dims<2>, std::layout_stride> src) {
  return execute(std::move(executor), gemm_fpx_op<T>{dst, mat, src});
}

}
