#include "HydroUpdate_base.h"
#include "RiemannSolvers.h"
#include "HydroUpdate_utils.h"

#include "boundary_conditions/BoundaryConditions.h"

namespace dyablo {
namespace{

using GhostedArray = ForeachCell::CellArray_global_ghosted;
using GlobalArray = ForeachCell::CellArray_global;
using PatchArray = ForeachCell::CellArray_patch;
using CellIndex = ForeachCell::CellIndex;
using FieldArray = UserData::FieldAccessor;

enum VarIndex_gravity {IGX, IGY, IGZ, IDR, IUR, IVR, IWR};

/**
 * Applies corrector step for gravity
 * @param Uin Initial values before update
 * @param iCell_Uin Position insides Uin/Uout (non ghosted)
 * @param dt time step
 * @param use_field Get gravity field from Uin
 * @param gx, gy, gz, scalar values when use_field == false
 * @param Uout Updated array after hydro without gravity
 **/
template<int ndim, typename State>
KOKKOS_INLINE_FUNCTION
void apply_gravity_correction( const FieldArray& Uin,
                               const FieldArray& Uin_g,
                               const CellIndex& iCell_Uin,
                               real_t dt,
                               bool use_field,
                               real_t gx, real_t gy, real_t gz,
                               const FieldArray& Uout ){
  if(use_field)
  {
    gx = Uin_g.at(iCell_Uin, IGX);
    gy = Uin_g.at(iCell_Uin, IGY);
    if (ndim == 3)
      gz = Uin_g.at(iCell_Uin, IGZ);
  }

  real_t rhoOld = Uin.at(iCell_Uin, State::Irho);
  
  real_t rhoNew = Uout.at(iCell_Uin, State::Irho);
  real_t rhou = Uout.at(iCell_Uin, State::Irho_vx);
  real_t rhov = Uout.at(iCell_Uin, State::Irho_vy);
  real_t ekin_old = rhou*rhou + rhov*rhov;
  real_t rhow;
  
  if (ndim == 3) {
    rhow = Uout.at(iCell_Uin, State::Irho_vz);
    ekin_old += rhow*rhow;
  }
  
  ekin_old = 0.5 * ekin_old / rhoNew;

  rhou += 0.5 * dt * gx * (rhoOld + rhoNew);
  rhov += 0.5 * dt * gy * (rhoOld + rhoNew);

  Uout.at(iCell_Uin, State::Irho_vx) = rhou;
  Uout.at(iCell_Uin, State::Irho_vy) = rhov;
  if (ndim == 3) {
    rhow += 0.5 * dt * gz * (rhoOld + rhoNew);
    Uout.at(iCell_Uin, State::Irho_vz) = rhow;
  }

  // Energy correction should be included in case of self-gravitation ?
  real_t ekin_new = rhou*rhou + rhov*rhov;
  if (ndim == 3)
    ekin_new += rhow*rhow;
  
  ekin_new = 0.5 * ekin_new / rhoNew;
  Uout.at(iCell_Uin, State::Ie_tot) += (ekin_new - ekin_old);
}

 template<int ndim, typename State>
 KOKKOS_INLINE_FUNCTION
   void apply_rad_source( const FieldArray& Uin,
                          const CellIndex& iCell_Uin,
                          const FieldArray& Uout,
                          real_t dt,
                          real_t rho_crit,
                          real_t krad
 ){
  
   // Gaz density
   real_t rho = Uout.at(iCell_Uin, State::Irho);

   // Factor
   real_t fact = std::exp(-krad*rho*dt);

   if(rho>rho_crit){
     Uout.at(iCell_Uin, State::IDR) = 1.0;
     Uout.at(iCell_Uin, State::IUR) = 0.0;
     Uout.at(iCell_Uin, State::IVR) = 0.0;
     if (ndim == 3)
       Uout.at(iCell_Uin, State::IWR) = 0.0;
   }
   else{
      Uout.at(iCell_Uin, State::IDR) = Uout.at(iCell_Uin, State::IDR)*fact;
      Uout.at(iCell_Uin, State::IUR) = Uout.at(iCell_Uin, State::IUR)*fact;
      Uout.at(iCell_Uin, State::IVR) = Uout.at(iCell_Uin, State::IVR)*fact;
     if (ndim == 3)
       Uout.at(iCell_Uin, State::IWR) = Uout.at(iCell_Uin, State::IWR)*fact;
   }
}

 template<int ndim, typename State>
 KOKKOS_INLINE_FUNCTION
   void apply_rad_chem( const FieldArray& Uin,
                          const CellIndex& iCell_Uin,
                          const FieldArray& Uout,
                          real_t dt,
                          real_t krad,
                          real_t rho_crit,
                          real_t aexp,
                          real_t clight
 ){
  
  // parameters for dummy absorption
 
  real_t omegam=0.302;
  real_t H0=70.3; //km/s/Mpc
  real_t dx=0.0889047; // must be the cell size in Mpc
  real_t boxlen=64*dx; // Mpc
  
  real_t G=6.67e-11;
  real_t Mpc=3.08e22; //m
  real_t H0SI=H0*1e3/Mpc; // s-1
  real_t massproton=1.67e-27; // kg
  real_t dxSI=dx*Mpc*aexp;//m

  // supercomoving "units"
  real_t rhostar=(3.*H0SI*H0SI)/(8*3.14159*G)*omegam;
  real_t nstar=1e12*rhostar/massproton;// <= 10^9 added to prevent overflows
  real_t tstar=(2./H0SI*sqrt(omegam)); 
  real_t rstar=boxlen*Mpc; // Normally rstar and vstar should be useless
  real_t vstar=rstar/tstar;

  // chemistry 
  real_t alphab=2.59e-19; // recombination rate at T=10 000K m3/s
  real_t sigma=6.3e-24; // ionisation cross-section m2

  // parameters

  // timestep
  real_t dtSI= dt*tstar*(aexp*aexp); //timestep in s

  //speedoflight
  //real_t cSI=clight*299792458;// speed of light in m/s <= should be this
  real_t cSI=clight*vstar/aexp; //speed of light in m/s

  //Photon Source
  real_t Ndot = 1e56; // photons/s created by a source
  //real_t NdotSI= 4.87e-13/(aexp*aexp*aexp); // photons/s/m3

   // LOCAL Gaz density
  real_t rho = Uout.at(iCell_Uin, State::Irho);
  real_t rhoSI= rho*rhostar/(aexp*aexp*aexp); // physical gas density in kg/m3
  real_t nHSI= rhoSI/massproton; // physical atom number density in atoms/m3

  // LOCAL Photon number Density

  real_t NSI =  Uout.at(iCell_Uin, State::IDR)*nstar/(aexp*aexp*aexp);

  // LOCAL Flux

  real_t FXSI = Uout.at(iCell_Uin, State::IUR); // In principle we need a full conversion to physical quantites but since F is not used it's not necessary
  real_t FYSI = Uout.at(iCell_Uin, State::IVR); // In principle we need a full conversion to physical quantites but since F is not used it's not necessary
  real_t FZSI = Uout.at(iCell_Uin, State::IWR); // In principle we need a full conversion to physical quantites but since F is not used it's not necessary

  // LOCAL IONISATION FRACTION

  real_t x =  Uout.at(iCell_Uin, State::IXE);

  //=============================================================
  // Let's GOOO

  // source of photons
  real_t deltaN=0.0;
  if(rho>rho_crit){
    deltaN = dtSI*(Ndot/(dxSI*dxSI*dxSI)); //increase in photons number density due to sources
    //deltaN=dtSI*NdotSI;
    NSI=NSI+deltaN;
  }

  //absorption
  
  // --> polynomial coefficients
  real_t m = (alphab)*nHSI*nHSI*dtSI;
  real_t n = nHSI-(alphab)*nHSI/(sigma*cSI)-alphab*nHSI*nHSI*dtSI;
  real_t p = -nHSI*(1+x) - NSI- 1./(sigma*cSI*dtSI);
  real_t q = NSI + nHSI*x+ x/(sigma*cSI*dtSI);


  //we need a root finder...
  // Raphson newton seems the best
  // xnew= x - (3*m*x*x +2*n*x +p)/(m*x*x*x +n*x*x +p*x +q);

  int nmax=500;
  real_t error=1e3;
  real_t xnew;
  real_t xold=x;
  int i=0;
  while((error>1e-2)&&(i<nmax)){
    real_t a=(m*xold*xold*xold +n*xold*xold +p*xold +q);
    real_t b=(3*m*xold*xold +2*n*xold +p);
    xnew = xold- a/b;
    if(isnan(xnew)){
      xnew=xold;
    }
    //xnew = xold - (m*xold*xold*xold +n*xold*xold +p*xold +q)/(3*m*xold*xold +2*n*xold +p);
    error=abs((xnew-xold)/xold);
    xold=xnew;
    i=i+1;
  }

  xnew=FMIN(0.9999,xnew);
  xnew=FMAX(0.,xnew);

  real_t fact=1.0+cSI*sigma*nHSI*dtSI*(1-xnew);
  
  if((i==nmax)||(isnan(xnew))||(xnew>1)||(xnew<0)){
    //printf("NSI=%e nHSI=%e dtsi=%e cSI=%e xold=%e xnew=%e fact=%e Nnew=%e deltaN=%e rho=%e error=%e iter=%d\n",NSI,nHSI,dtSI,cSI,xold,xnew,fact,NSI/nstar*(aexp*aexp*aexp),deltaN,rho,error,i);
  }
  
  real_t NSIold=NSI;
  FXSI=FXSI/fact;
  FYSI=FYSI/fact;
  FZSI=FZSI/fact;
  NSI=NSI/fact;

  NSI=(NSI/nstar)*(aexp*aexp*aexp); // switch back to code units

  if(isnan(NSI)){
    printf("nan NSI fact=%e NSIold=%e\n",fact,NSIold);
  }
  // We are done
  Uout.at(iCell_Uin, State::IDR)=FMAX(NSI,1e-18); // there should be a NSMIN like PMIN
  Uout.at(iCell_Uin, State::IUR)=FXSI;
  Uout.at(iCell_Uin, State::IVR)=FYSI;
  Uout.at(iCell_Uin, State::IWR)=FZSI;
  Uout.at(iCell_Uin, State::IXE)=xnew;

}

template<int ndim, typename State>
KOKKOS_INLINE_FUNCTION
  void apply_rad_source_bunny( const FieldArray& Uin,
                               const CellIndex& iCell_Uin,
                               const FieldArray& Uout, 
			                         real_t x, real_t y, real_t z
){

  real_t x1=0.25,y1=0.25,z1=0.5;
  real_t r1=(x-x1)*(x-x1)+(y-y1)*(y-y1)+(z-z1)*(z-z1);
  real_t x2=0.25,y2=0.75,z2=0.5;
  real_t r2=(x-x2)*(x-x2)+(y-y2)*(y-y2)+(z-z2)*(z-z2);
  
  if(r1<(0.05*0.05)){
    real_t rhoNew= 1.0;
    Uout.at(iCell_Uin,State::IDR)=rhoNew;
    Uout.at(iCell_Uin,State::IUR)=rhoNew*0.1/SQRT(2.);
    Uout.at(iCell_Uin,State::IVR)=rhoNew*0.1/SQRT(2.);
    if (ndim == 3)
      Uout.at(iCell_Uin,State::IWR)=0.;
  }

  if(r2<(0.05*0.05)){
    real_t rhoNew= 1.0;
    Uout.at(iCell_Uin,State::IDR)=rhoNew;
    Uout.at(iCell_Uin,State::IUR)=rhoNew*0.1/SQRT(2.);
    Uout.at(iCell_Uin,State::IVR)=-rhoNew*0.1/SQRT(2.);
    if (ndim == 3)
      Uout.at(iCell_Uin,State::IWR)=0.;
  }
}


template<int ndim, typename State>
KOKKOS_INLINE_FUNCTION
  void apply_rad_source_single( const FieldArray& Uin,
                               const CellIndex& iCell_Uin,
                               const FieldArray& Uout, 
			                         real_t x, real_t y, real_t z
){

  real_t x1=0.5,y1=0.5,z1=0.5;
  real_t r1=(x-x1)*(x-x1)+(y-y1)*(y-y1)+(z-z1)*(z-z1);
  
  if(r1<(0.05*0.05)){
    real_t rhoNew = 1.0;
    Uout.at(iCell_Uin, State::IDR) = rhoNew;
    Uout.at(iCell_Uin, State::IUR) = 0.0;
    Uout.at(iCell_Uin, State::IVR) = 0.0;
    if (ndim == 3)
      Uout.at(iCell_Uin, State::IWR) = 0.0;
  }
}

}// namespace
}// namespace dyablo

#include "hydro/CopyGhostBlockCellData.h"

namespace dyablo {

/**
 * @brief Euler update algorithm
 * 
 * @tparam State the type of state to treat
 */
template<typename State_>
class HydroUpdate_euler : public HydroUpdate {
public:
  using State     = State_;
  using PrimState = typename State::PrimState;
  using ConsState = typename State::ConsState;

  HydroUpdate_euler(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    timers(timers),
    params(configMap),
    bc_manager(configMap),
    has_rhd( configMap.getValue<std::string>("hydro", "update", "HydroUpdate_hancock").find("RHD") != std::string::npos ),
    rho_crit(configMap.getValue<real_t>("rad", "rho_crit", 0.3)),
    krad(configMap.getValue<real_t>("rad", "krad", 1.0)),
    clight(configMap.getValue<real_t>("rad", "clight", 0.1)),
    rhd_type(configMap.getValue<RHDType>("rad", "rhd_type", EXP)),
    gravity_type(configMap.getValue<GravityType>("gravity", "gravity_type", GRAVITY_NONE)),
    well_balanced(configMap.getValue<bool>("hydro", "well_balanced", false))
  {
    if (gravity_type & GRAVITY_CONSTANT) {
      gx = configMap.getValue<real_t>("gravity", "gx", 0.0);
      gy = configMap.getValue<real_t>("gravity", "gy", 0.0);
      gz = configMap.getValue<real_t>("gravity", "gz", 0.0);
    } 

    DYABLO_ASSERT_HOST_RELEASE((std::is_same_v<PrimState, PrimHydroState> || !well_balanced), 
                               "Well balanced scheme not implemented for MHD solvers yet !");
  }

  ~HydroUpdate_euler() {}

  /**
   * @brief Solves hydro for one step using the euler method
   * 
   * @param Uin the input global array
   * @param Uout the output global array
   * @param dt the timestep
   */
  void update( UserData& U, ScalarSimulationData& scalar_data) 
  {
    uint32_t ndim = foreach_cell.getDim();
    if (ndim == 2)
      update_aux<2>(U, scalar_data);
    else if (ndim == 3)
      update_aux<3>(U, scalar_data);  
    else
      DYABLO_ASSERT_HOST_RELEASE(false, "invalid ndim = " << ndim);
  }

  template< 
    int ndim >
  void update_aux( UserData& U, ScalarSimulationData& scalar_data) 
  {

    real_t dt = scalar_data.get<real_t>("dt");
    real_t aexp=scalar_data.get<real_t>("aexp");

    const RiemannParams& params = this->params; 
    const GravityType gravity_type = this->gravity_type;
    const RHDType rhd_type = this->rhd_type;

    auto bc_manager = this->bc_manager;

    bool has_gravity = gravity_type!=GRAVITY_NONE;
    bool gravity_use_field = gravity_type&GRAVITY_FIELD;
    [[maybe_unused]] bool gravity_use_scalar = gravity_type==GRAVITY_CST_SCALAR;
    real_t gx = this->gx, gy = this->gy, gz = this->gz;
    bool has_rhd = this->has_rhd;
    real_t rho_crit = this->rho_crit;
    real_t krad = this->krad;
    real_t clight = this->clight;

    GravityInfo ginfo {gx, gy, gz, 
                       has_gravity && gravity_use_scalar,
                       this->well_balanced};

    DYABLO_ASSERT_HOST_RELEASE( !has_gravity || ( gravity_use_field != gravity_use_scalar ),
      "If gravity is on it must either use the force field from U or a constant scalar force field"  );

    Timers& timers = this->timers; 

    ForeachCell& foreach_cell = this->foreach_cell;

    auto fields_info = ConsState::getFieldsInfo();
    UserData::FieldAccessor Uin = U.getAccessor( fields_info );
    UserData::FieldAccessor Uin_g;
    if( gravity_use_field )
      Uin_g = U.getAccessor( {{"gx",IGX}, {"gy",IGY}, {"gz",IGZ}} );
    auto fields_info_next = fields_info;
    for( auto& p : fields_info_next )
      p.name += "_next";
    UserData::FieldAccessor Uout = U.getAccessor( fields_info_next );

    auto fm_prim = PrimState::getFieldManager().get_id2index();
    auto fm_cons = ConsState::getFieldManager().get_id2index();
    
    // Create abstract temporary ghosted arrays for patches 
    PatchArray::Ref Ugroup_ = foreach_cell.reserve_patch_tmp("Ugroup", 2, 2, (ndim == 3)?2:0, fm_cons, State::N);
    PatchArray::Ref Qgroup_ = foreach_cell.reserve_patch_tmp("Qgroup", 2, 2, (ndim == 3)?2:0, fm_prim, State::N);
    
    timers.get("HydroUpdate_euler").start();

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    // Iterate over patches
    foreach_cell.foreach_patch( "HydroUpdate_euler::update",
      PATCH_LAMBDA( const ForeachCell::Patch& patch )
    {
      PatchArray Ugroup = patch.allocate_tmp(Ugroup_);
      PatchArray Qgroup = patch.allocate_tmp(Qgroup_);

      // Copy non ghosted array Uin into temporary ghosted Ugroup with two ghosts
      patch.foreach_cell(Ugroup, CELL_LAMBDA(const CellIndex& iCell_Ugroup)
      {
        copyGhostBlockCellData<ndim, State>(
          Uin, iCell_Ugroup, 
          cellmetadata,
          bc_manager,
          Ugroup);
      });

      patch.foreach_cell(Ugroup, CELL_LAMBDA(const CellIndex& iCell_Ugroup)
      { 
        compute_primitives<ndim, State>(params, Ugroup, iCell_Ugroup, Qgroup);
      });
      
      patch.foreach_cell( Uout.getShape(), CELL_LAMBDA(const CellIndex& iCell_Uout)
      {
        auto size = cellmetadata.getCellSize(iCell_Uout);

        ConsState u0{};
        getConservativeState<ndim>(Uin,  iCell_Uout, u0);
        setConservativeState<ndim>(Uout, iCell_Uout, u0);

        euler_update<ndim, State>(params, IX, iCell_Uout, Uin, Qgroup, dt, size[IX], bc_manager, ginfo, Uout);
        euler_update<ndim, State>(params, IY, iCell_Uout, Uin, Qgroup, dt, size[IY], bc_manager, ginfo, Uout);
        if(ndim==3)   
          euler_update<ndim, State>(params, IZ, iCell_Uout, Uin, Qgroup, dt, size[IZ], bc_manager, ginfo, Uout);
      
        // Applying correction step for gravity
        if (has_gravity && !ginfo.apply_gravity_in_step)
          apply_gravity_correction<ndim, ConsState>(Uin, Uin_g, iCell_Uout, dt, gravity_use_field, gx, gy, gz, Uout);

        // Beams For Rhd
        if(has_rhd){

          auto cen = cellmetadata.getCellCenter(iCell_Uout);

          if(rhd_type==BUNNY)
            apply_rad_source_bunny<ndim, ConsRHDState>(Uin, iCell_Uout, Uout, cen[IX], cen[IY], cen[IZ]);
          else if(rhd_type==ONESOURCE)
            apply_rad_source_single<ndim, ConsRHDState>(Uin, iCell_Uout, Uout, cen[IX], cen[IY], cen[IZ]);
          else if(rhd_type==EXP)
            apply_rad_source<ndim, ConsRHDState>(Uin, iCell_Uout, Uout, dt, rho_crit, krad);
          else
            apply_rad_chem<ndim, ConsRHDState>(Uin, iCell_Uout, Uout, dt, krad, rho_crit, aexp, clight);
        }
      });
    });

    clean_negative_primitive_values<ndim, State>(foreach_cell, Uout, params.gamma0, params.smallr, params.smallp);

    timers.get("HydroUpdate_euler").stop();
  }

private:
  ForeachCell& foreach_cell;
  
  Timers& timers;  

  RiemannParams params;

  BoundaryConditions bc_manager;
  bool has_rhd;
  real_t rho_crit, krad, clight;
  RHDType rhd_type;
  GravityType gravity_type;
  real_t gx, gy, gz;
  bool well_balanced;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::HydroUpdateFactory, 
                  dyablo::HydroUpdate_euler<dyablo::HydroState>, 
                  "HydroUpdate_euler")

FACTORY_REGISTER( dyablo::HydroUpdateFactory, 
                  dyablo::HydroUpdate_euler<dyablo::MHDState>, 
                  "MHDUpdate_euler")

FACTORY_REGISTER( dyablo::HydroUpdateFactory, 
                  dyablo::HydroUpdate_euler<dyablo::GLMMHDState>, 
                  "GLMMHDUpdate_euler")

FACTORY_REGISTER( dyablo::HydroUpdateFactory, 
                  dyablo::HydroUpdate_euler<dyablo::RHDState>, 
                  "RHDUpdate_euler")

