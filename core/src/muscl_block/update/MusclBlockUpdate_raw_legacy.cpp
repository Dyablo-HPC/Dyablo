#include "muscl_block/update/MusclBlockUpdate_raw_legacy.h"

#include "muscl_block/utils_block.h"
#include "muscl_block/CopyInnerBlockCellData.h"
#include "muscl_block/CopyGhostBlockCellData.h"
#include "muscl_block/ConvertToPrimitivesHydroFunctor.h"

#include "utils/monitoring/Timers.h"

namespace dyablo { 
namespace muscl_block {

struct MusclBlockUpdate_raw_legacy::Data{
  const ConfigMap& configMap;
  const HydroParams& params;  
  AMRmesh& pmesh;
  const id2index_t fm;
  uint32_t nbOctsPerGroup;  
  uint32_t bx, by, bz;    
  
  Timers& timers;  
};

MusclBlockUpdate_raw_legacy::MusclBlockUpdate_raw_legacy(
  const ConfigMap& configMap,
  const HydroParams& params, 
  AMRmesh& pmesh,
  const id2index_t& fm,
  uint32_t bx, uint32_t by, uint32_t bz,
  Timers& timers )
 : pdata(new Data
    {configMap, 
    params, 
    pmesh, 
    fm,
    pmesh.getNumOctants(),
    bx, by, bz,
    timers})
{
  pdata->nbOctsPerGroup = std::min( 
      pmesh.getNumOctants(), 
      (uint32_t)configMap.getInteger("amr","nbOctsPerGroup",pmesh.getNumOctants()));

}

MusclBlockUpdate_raw_legacy::~MusclBlockUpdate_raw_legacy()
{}

namespace{

using offsets_t = LightOctree::offset_t;

KOKKOS_INLINE_FUNCTION
real_t slope_unsplit_scalar(const DataArrayBlock& Qgroup,
                            int slope_type,
                            uint32_t ic,
                            uint32_t ip,
                            uint32_t im,
                            uint32_t ivar,
                            uint32_t iOct_local)
{
  real_t dq = 0;

  if (slope_type == 1 or slope_type == 2)
  {
    const real_t q = Qgroup(ic, ivar, iOct_local);
    const real_t qPlus = Qgroup(ip, ivar, iOct_local);
    const real_t qMinus = Qgroup(im, ivar, iOct_local);

    // slopes in first coordinate direction
    const real_t dlft = slope_type * (q - qMinus);
    const real_t drgt = slope_type * (qPlus - q);
    const real_t dcen = HALF_F * (qPlus - qMinus);
    const real_t dsgn = (dcen >= ZERO_F) ? ONE_F : -ONE_F;
    if( std::isnan(dlft) or std::isnan(drgt)  ) return std::nan("");
    const real_t slop = fmin(FABS(dlft), FABS(drgt));
    real_t dlim = slop;
    if ((dlft * drgt) <= ZERO_F)
      dlim = ZERO_F;
    dq = dsgn * fmin(dlim, FABS(dcen));
  }

  return dq;

} // slope_unsplit_scalar

void compute_slopes(
  const MusclBlockUpdate_raw_legacy::Data& data,
  const DataArrayBlock& Qgroup,
  const DataArrayBlock& SlopesX,
  const DataArrayBlock& SlopesY,
  const DataArrayBlock& SlopesZ,
  uint32_t nbOctsInGroup)
{
  const HydroParams& params = data.params;
  const id2index_t& fm = data.fm;
  uint32_t bx = data.bx, by = data.by, bz = data.bz;  

  int slope_type = params.settings.slope_type;

  uint32_t bx1 = bx+2;
  uint32_t by1 = by+2;
  uint32_t bz1 = bz+2;
  uint32_t nbCellsPerBlock = bx1*by1*bz1;
  uint32_t bx_g = bx+4;
  uint32_t by_g = by+4;
  //uint32_t bz_g = bz+4;

  Kokkos::parallel_for( "Godunov::compute_slopes",
    nbOctsInGroup*nbCellsPerBlock,
    KOKKOS_LAMBDA(uint32_t index)
  {
    // convert index to coordinates in ghosted block (minus 1 !)
    //index = i + bx1 * j + bx1 * by1 * k
    uint32_t iOct_local = index/nbCellsPerBlock;
    index = index%nbCellsPerBlock;
    const int k = index / (bx1*by1);
    const int j = (index - k*bx1*by1 )/ bx1;
    const int i = index - j * bx1 - k*bx1*by1 ;

    const uint32_t ib = (i + 1) + bx_g * (j + 1) + by_g * bx_g  *( k + 1 );

    // neighbor along x axis
    uint32_t ibp1 = ib + 1;
    uint32_t ibm1 = ib - 1;

    SlopesX(ib, fm[ID], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[ID], iOct_local);
    SlopesX(ib, fm[IP], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IP], iOct_local);
    SlopesX(ib, fm[IU], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IU], iOct_local);
    SlopesX(ib, fm[IV], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IV], iOct_local);
    SlopesX(ib, fm[IW], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IW], iOct_local);

    // neighbor along y axis
    ibp1 = ib + bx_g;
    ibm1 = ib - bx_g;

    SlopesY(ib, fm[ID], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[ID], iOct_local);
    SlopesY(ib, fm[IP], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IP], iOct_local);
    SlopesY(ib, fm[IU], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IU], iOct_local);
    SlopesY(ib, fm[IV], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IV], iOct_local);
    SlopesY(ib, fm[IW], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IW], iOct_local);

    // neighbor along y axis
    ibp1 = ib + bx_g*by_g;
    ibm1 = ib - bx_g*by_g;

    SlopesZ(ib, fm[ID], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[ID], iOct_local);
    SlopesZ(ib, fm[IP], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IP], iOct_local);
    SlopesZ(ib, fm[IU], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IU], iOct_local);
    SlopesZ(ib, fm[IV], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IV], iOct_local);
    SlopesZ(ib, fm[IW], iOct_local) =
        slope_unsplit_scalar(Qgroup, slope_type, ib, ibp1, ibm1, fm[IW], iOct_local);
  });
}

KOKKOS_INLINE_FUNCTION
HydroState3d get_hydrostate(
        const DataArrayBlock& Xgroup, const id2index_t& fm,
        uint32_t index, uint32_t iOct_local)
{
  HydroState3d q;

  q[ID] = Xgroup(index, fm[ID], iOct_local);
  q[IP] = Xgroup(index, fm[IP], iOct_local);
  q[IU] = Xgroup(index, fm[IU], iOct_local);
  q[IV] = Xgroup(index, fm[IV], iOct_local);
  q[IW] = Xgroup(index, fm[IW], iOct_local);

  return q;
}

KOKKOS_INLINE_FUNCTION
HydroState3d reconstruct_state_3d(const HydroState3d& q,
                                  const DataArrayBlock& SlopesX,
                                  const DataArrayBlock& SlopesY,
                                  const DataArrayBlock& SlopesZ,
                                  const id2index_t& fm,
                                  real_t gamma,
                                  real_t smallr,
                                  uint32_t index,
                                  uint32_t iOct_local,
                                  offsets_t offsets,
                                  real_t dtdx,
                                  real_t dtdy,
                                  real_t dtdz)
{
  // retrieve primitive variables in current quadrant
  const real_t r = q[ID];
  const real_t p = q[IP];
  const real_t u = q[IU];
  const real_t v = q[IV];
  const real_t w = q[IW];

  // retrieve variations = dx * slopes
  const real_t drx = SlopesX(index, fm[ID], iOct_local) * 0.5;
  const real_t dpx = SlopesX(index, fm[IP], iOct_local) * 0.5;
  const real_t dux = SlopesX(index, fm[IU], iOct_local) * 0.5;
  const real_t dvx = SlopesX(index, fm[IV], iOct_local) * 0.5;
  const real_t dwx = SlopesX(index, fm[IW], iOct_local) * 0.5;

  const real_t dry = SlopesY(index, fm[ID], iOct_local) * 0.5;
  const real_t dpy = SlopesY(index, fm[IP], iOct_local) * 0.5;
  const real_t duy = SlopesY(index, fm[IU], iOct_local) * 0.5;
  const real_t dvy = SlopesY(index, fm[IV], iOct_local) * 0.5;
  const real_t dwy = SlopesY(index, fm[IW], iOct_local) * 0.5;

  const real_t drz = SlopesZ(index, fm[ID], iOct_local) * 0.5;
  const real_t dpz = SlopesZ(index, fm[IP], iOct_local) * 0.5;
  const real_t duz = SlopesZ(index, fm[IU], iOct_local) * 0.5;
  const real_t dvz = SlopesZ(index, fm[IV], iOct_local) * 0.5;
  const real_t dwz = SlopesZ(index, fm[IW], iOct_local) * 0.5;

  // source terms (with transverse derivatives)
  const real_t sr0 = (-u * drx - dux * r) * dtdx + (-v * dry - dvy * r) * dtdy + (-w * drz - dwz * r) * dtdz;
  const real_t su0 = (-u * dux - dpx / r) * dtdx + (-v * duy) * dtdy + (-w * duz) * dtdz;
  const real_t sv0 = (-u * dvx) * dtdx + (-v * dvy - dpy / r) * dtdy + (-w * dvz) * dtdz;
  const real_t sw0 = (-u * dwx) * dtdx + (-v * dwy) * dtdy + (-w * dwz - dpz / r) * dtdz;
  const real_t sp0 = (-u * dpx - dux * gamma * p) * dtdx + (-v * dpy - dvy * gamma * p) * dtdy + (-w * dpz - dwz * gamma * p) * dtdz;

  // reconstruct state on interface
  HydroState3d qr;

  qr[ID] = r + sr0 + offsets[IX] * drx + offsets[IY] * dry + offsets[IZ] * drz;
  qr[IP] = p + sp0 + offsets[IX] * dpx + offsets[IY] * dpy + offsets[IZ] * dpz;
  qr[IU] = u + su0 + offsets[IX] * dux + offsets[IY] * duy + offsets[IZ] * duz;
  qr[IV] = v + sv0 + offsets[IX] * dvx + offsets[IY] * dvy + offsets[IZ] * dvz;
  qr[IW] = w + sw0 + offsets[IX] * dwx + offsets[IY] * dwy + offsets[IZ] * dwz;

  qr[ID] = fmax(smallr, qr[ID]);

  return qr;
}


using HydroState = HydroState3d;

KOKKOS_INLINE_FUNCTION
HydroState riemann_hllc(
      real_t gamma0,
      real_t smallr,
      real_t smallp,
      real_t smallc,
      const HydroState& qleft,
		  const HydroState& qright)
{
  const real_t entho = ONE_F / (gamma0 - ONE_F);
  
  // Left variables
  real_t rl = fmax(qleft[ID], smallr);
  real_t pl = fmax(qleft[IP], rl*smallp);
  real_t ul =      qleft[IU];
    
  real_t ecinl = HALF_F*rl*ul*ul;
  ecinl += HALF_F*rl*qleft[IV]*qleft[IV];
  if (std::is_same<HydroState,HydroState3d>::value)
    ecinl += HALF_F*rl*qleft[IW]*qleft[IW];
  
  real_t etotl = pl*entho+ecinl;
  real_t ptotl = pl;

  // Right variables
  real_t rr = fmax(qright[ID], smallr);
  real_t pr = fmax(qright[IP], rr*smallp);
  real_t ur =      qright[IU];

  real_t ecinr = HALF_F*rr*ur*ur;
  ecinr += HALF_F*rr*qright[IV]*qright[IV];
  if (std::is_same<HydroState,HydroState3d>::value)
    ecinr += HALF_F*rr*qright[IW]*qright[IW];
  
  real_t etotr = pr*entho+ecinr;
  real_t ptotr = pr;
    
  // Find the largest eigenvalues in the normal direction to the interface
  real_t cfastl = SQRT(fmax(gamma0*pl/rl,smallc*smallc));
  real_t cfastr = SQRT(fmax(gamma0*pr/rr,smallc*smallc));

  // Compute HLL wave speed
  real_t SL = fmin(ul,ur) - fmax(cfastl,cfastr);
  real_t SR = fmax(ul,ur) + fmax(cfastl,cfastr);

  // Compute lagrangian sound speed
  real_t rcl = rl*(ul-SL);
  real_t rcr = rr*(SR-ur);
    
  // Compute acoustic star state
  real_t ustar    = (rcr*ur   +rcl*ul   +  (ptotl-ptotr))/(rcr+rcl);
  real_t ptotstar = (rcr*ptotl+rcl*ptotr+rcl*rcr*(ul-ur))/(rcr+rcl);

  // Left star region variables
  real_t rstarl    = rl*(SL-ul)/(SL-ustar);
  real_t etotstarl = ((SL-ul)*etotl-ptotl*ul+ptotstar*ustar)/(SL-ustar);
    
  // Right star region variables
  real_t rstarr    = rr*(SR-ur)/(SR-ustar);
  real_t etotstarr = ((SR-ur)*etotr-ptotr*ur+ptotstar*ustar)/(SR-ustar);
    
  // Sample the solution at x/t=0
  real_t ro, uo, ptoto, etoto;
  if (SL > ZERO_F) {
    ro=rl;
    uo=ul;
    ptoto=ptotl;
    etoto=etotl;
  } else if (ustar > ZERO_F) {
    ro=rstarl;
    uo=ustar;
    ptoto=ptotstar;
    etoto=etotstarl;
  } else if (SR > ZERO_F) {
    ro=rstarr;
    uo=ustar;
    ptoto=ptotstar;
    etoto=etotstarr;
  } else {
    ro=rr;
    uo=ur;
    ptoto=ptotr;
    etoto=etotr;
  }
  
  HydroState flux;
  // Compute the Godunov flux
  flux[ID] = ro*uo;
  flux[IU] = ro*uo*uo+ptoto;
  flux[IP] = (etoto+ptoto)*uo;
  if (flux[ID] > ZERO_F) {
    flux[IV] = flux[ID]*qleft[IV];
  } else {
    flux[IV] = flux[ID]*qright[IV];
  }

  if (std::is_same<HydroState,HydroState3d>::value) {
    if (flux[ID] > ZERO_F) {
      flux[IW] = flux[ID]*qleft[IW];
    } else {
      flux[IW] = flux[ID]*qright[IW];
    }
  }

  return flux;
}

void compute_fluxes_and_update(
  const MusclBlockUpdate_raw_legacy::Data& data,
  const DataArrayBlock& Ugroup,
  const DataArrayBlock& Qgroup,
  const DataArrayBlock& SlopesX,
  const DataArrayBlock& SlopesY,
  const DataArrayBlock& SlopesZ,
  const DataArrayBlock& Uout,
  uint32_t nbOctsInGroup, uint32_t group_begin, real_t dt)
{
  const HydroParams& params = data.params;
  const LightOctree& lmesh = data.pmesh.getLightOctree();
  const id2index_t& fm = data.fm;
  uint32_t bx = data.bx, by = data.by, bz = data.bz;  

  assert(params.riemannSolverType == RIEMANN_HLLC);
  real_t gamma = params.settings.gamma0;
  real_t smallr = params.settings.smallr;
  real_t smallp = params.settings.smallp;
  real_t smallc = params.settings.smallc;
  real_t Lx = params.xmax - params.xmin;
  real_t Ly = params.ymax - params.ymin;
  real_t Lz = params.zmax - params.zmin;

  uint32_t nbCellsPerBlock = bx*by*bz;
  uint32_t bx_g = bx+4;
  uint32_t by_g = by+4;
  //uint32_t bz_g = bz+4;

  Kokkos::parallel_for( "Godunov::compute_fluxes_and_update",
    nbOctsInGroup*nbCellsPerBlock,
    KOKKOS_LAMBDA(uint32_t index)
  {
    uint32_t iOct_local = index/nbCellsPerBlock;
    index = index%nbCellsPerBlock;
    const uint32_t k = index / (bx*by);
    const uint32_t j = (index - k*bx*by) / bx;
    const uint32_t i = index - k*bx*by - j*bx;

    uint32_t iOct = group_begin + iOct_local;

    // compute dx / dy
    const real_t dx = lmesh.getSize({iOct,false}) * Lx / bx;
    const real_t dy = lmesh.getSize({iOct,false}) * Ly / by;
    const real_t dz = lmesh.getSize({iOct,false}) * Lz / bz;

    const real_t dtdx = dt / dx;
    const real_t dtdy = dt / dy;
    const real_t dtdz = dt / dz;

    // ig is position inside inner block of ghosted block
    const uint32_t ig = (i + 2) + bx_g * (j + 2) + bx_g * by_g * (k + 2);

    // get current location primitive variables state
    HydroState3d qprim = get_hydrostate(Qgroup, fm, ig, iOct_local);
    // fluxes will be accumulated in qcons
    HydroState3d qcons = get_hydrostate(Ugroup, fm, ig, iOct_local);

    auto process_axis = [&]( ComponentIndex3D dir, FACE_ID face)
    {
      offsets_t offsets = {0,0,0};
      int32_t face_sign = (face == FACE_LEFT) ? -1 : 1;
      offsets[dir] = -face_sign; 
      int32_t ioffset = - ( offsets[IX] + bx_g * offsets[IY] + bx_g*by_g*offsets[IZ] );
      
      // get state in neighbor along dir
      HydroState3d qprim_n = get_hydrostate(Qgroup, fm, ig + ioffset, iOct_local);

      // reconstruct "left/right" state
      HydroState3d qout = reconstruct_state_3d(
          qprim_n, 
          SlopesX, SlopesY, SlopesZ,
          fm,
          gamma, smallr,
          ig + ioffset, iOct_local, offsets, 
          dtdx, dtdy, dtdz);

      // step 2 : reconstruct state in current cell (offset is negated compared to other cell)
      offsets[IX] = - offsets[IX];
      offsets[IY] = - offsets[IY];
      offsets[IZ] = - offsets[IZ];
      HydroState3d qin = reconstruct_state_3d(
            qprim, 
            SlopesX, SlopesY, SlopesZ,
            fm,
            gamma, smallr,
            ig, iOct_local, offsets, 
            dtdx, dtdy, dtdz);

      HydroState3d& qL = (face==FACE_LEFT) ? qout : qin;
      HydroState3d& qR = (face==FACE_LEFT) ? qin : qout;

      VarIndex swap_component = (dir==IX) ? IU : (dir==IY) ? IV : IW;

      // riemann solver along Y or Z direction requires to 
      // swap velocity components
      swap(qL[IU], qL[swap_component]);
      swap(qR[IU], qR[swap_component]);

      // step 4 : compute flux (Riemann solver)
      HydroState3d flux = riemann_hllc(
          gamma, smallr, smallp, smallc, qL, qR );

      swap(flux[IU], flux[swap_component]);

      // step 5 : accumulate flux in current cell
      qcons -= flux * ( offsets[IX] * dtdx + offsets[IY] * dtdy + offsets[IZ] * dtdz ) ;
    };
    process_axis(IX, FACE_LEFT);
    process_axis(IX, FACE_RIGHT);
    process_axis(IY, FACE_LEFT);
    process_axis(IY, FACE_RIGHT);
    process_axis(IZ, FACE_LEFT);
    process_axis(IZ, FACE_RIGHT);

    // lastly update conservative variable in U2
    uint32_t index_non_ghosted = i + bx * j + bx*by *k; //(i-1) + bx * (j-1);

    Uout(index_non_ghosted, fm[ID], iOct) = qcons[ID];
    Uout(index_non_ghosted, fm[IP], iOct) = qcons[IP];
    Uout(index_non_ghosted, fm[IU], iOct) = qcons[IU];
    Uout(index_non_ghosted, fm[IV], iOct) = qcons[IV];
    Uout(index_non_ghosted, fm[IW], iOct) = qcons[IW];
  });

  
}

} // namespace

void MusclBlockUpdate_raw_legacy::update(DataArrayBlock U, DataArrayBlock Ughost,
                                     DataArrayBlock Uout, 
                                     real_t dt)
{
  
  const ConfigMap& configMap = pdata->configMap;
  const HydroParams& params = pdata->params;  
  const LightOctree& lmesh = pdata->pmesh.getLightOctree();
  const id2index_t& fm = pdata->fm;

  uint32_t nbOctsPerGroup = pdata->nbOctsPerGroup;  
  uint32_t bx = pdata->bx, by = pdata->by, bz = pdata->bz;  
  Timers& timers = pdata->timers; 

  uint32_t ghostWidth = 2;

  uint32_t nbOcts = lmesh.getNumOctants();
  uint32_t nbGroup = (nbOcts + nbOctsPerGroup - 1) / nbOctsPerGroup;
  
  uint32_t nbFields = U.extent(1);
  uint32_t bx_g = bx + 2*ghostWidth;
  uint32_t by_g = by + 2*ghostWidth;
  uint32_t bz_g = bz + 2*ghostWidth;
  DataArrayBlock Ugroup("Ugroup", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);
  DataArrayBlock Qgroup("Qgroup", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);
  DataArrayBlock SlopesX("SlopesX", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);
  DataArrayBlock SlopesY("SlopesY", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);
  DataArrayBlock SlopesZ("SlopesZ", bx_g*by_g*bz_g, nbFields, nbOctsPerGroup);

  InterfaceFlags interface_flags(nbOctsPerGroup);

  for (uint32_t iGroup = 0; iGroup < nbGroup; ++iGroup) 
  {
    uint32_t nbOctsInGroup = std::min(nbOctsPerGroup, nbOcts-iGroup*nbOctsPerGroup);

    timers.get("block copy").start();

    // Copy data from U to Ugroup
    CopyInnerBlockCellDataFunctor::apply(configMap, params, fm,
                                       {bx,by,bz},
                                       ghostWidth,
                                       nbOcts,
                                       nbOctsPerGroup,
                                       U, Ugroup, 
                                       iGroup);
    CopyGhostBlockCellDataFunctor::apply(lmesh,
                                        configMap,
                                        params,
                                        fm,
                                        {bx,by,bz},
                                        ghostWidth,
                                        nbOctsPerGroup,
                                        U,
                                        Ughost,
                                        Ugroup, 
                                        iGroup,
                                        interface_flags);

    timers.get("block copy").stop();

    // start main computation
    timers.get("godunov").start();

    // convert conservative variable into primitives ones for the given group
    ConvertToPrimitivesHydroFunctor::apply(configMap,
                                         params, 
                                         fm,
                                         {bx,by,bz},
                                         ghostWidth,
                                         nbOcts,
                                         nbOctsPerGroup,
                                         iGroup,
                                         Ugroup, 
                                         Qgroup);

    // perform time integration :
    {
      compute_slopes( *pdata, 
        Qgroup, SlopesX, SlopesY, SlopesZ, 
        nbOctsInGroup );
      compute_fluxes_and_update( *pdata, 
        Ugroup, Qgroup, SlopesX, SlopesY, SlopesZ, Uout, 
        nbOctsInGroup, iGroup*nbOctsPerGroup, dt );
    }

    timers.get("godunov").stop();
  }
}

}// namespace dyablo
}// namespace muscl_block

FACTORY_REGISTER( dyablo::muscl_block::MusclBlockUpdateFactory, dyablo::muscl_block::MusclBlockUpdate_raw_legacy, "MusclBlockUpdate_raw_legacy" );

