#include "ionization/IonizationUpdate_base.h"
#include "ionization/Ionization_utils.h"
#include "states/State_forward.h"
#include "hydro/HydroUpdate_utils.h"

namespace dyablo {
namespace{


using GhostedArray = ForeachCell::CellArray_global_ghosted;
using GlobalArray = ForeachCell::CellArray_global;
using PatchArray = ForeachCell::CellArray_patch;
using CellIndex = ForeachCell::CellIndex;
using FieldArray = UserData::FieldAccessor;

enum VarIndex_rad {IDR, IUR, IVR, IWR, IXE};


template<int ndim, typename State>
KOKKOS_INLINE_FUNCTION
  void apply_rad_source_bunny( const CellIndex& iCell_Uin,
                               const FieldArray& Uout, 
			                         real_t x, real_t y, real_t z)
{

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
   void apply_rad_chem( const CellIndex& iCell_Uin,
                        const FieldArray& Uout,
                        real_t xpos, real_t ypos, real_t zpos, real_t gamma0, real_t rho_crit,
                        real_t dt, real_t dx, real_t ctilde, real_t aexp, real_t tstar, real_t box_size, real_t rhostar, 
                        real_t vstar, real_t size, real_t Ndot, RadType mode,
                        bool apply_cooling, bool dynamic, real_t sigma_n_c, real_t sigma_e_c, real_t typical_energy)
{
  
  real_t dtSI = dt*tstar*(aexp*aexp); // Timestep in s
  real_t dxSI = dx*aexp; // dx in m
  real_t nstar = rhostar/Units::PROTON_MASS;

   // Local Gaz density
  real_t rho = Uout.at(iCell_Uin, State::Irho);
  real_t rhoSI = rho*rhostar/(aexp*aexp*aexp); // Physical gas density in kg/m3. We expect to have rhoSI = 1e3*mass_proton 
  real_t nHSI = rhoSI/Units::PROTON_MASS; // Physical atom number density in atoms/m3

  // Local Photon number Density
  real_t Norg = Uout.at(iCell_Uin, State::IDR);
  real_t NSI = Norg*nstar/(aexp*aexp*aexp);

  // Local Flux. 
  // In principle we need a full conversion to physical quantites but since F is not used it's not necessary
  real_t FXSI = Uout.at(iCell_Uin, State::IUR);
  real_t FYSI = Uout.at(iCell_Uin, State::IVR);
  real_t FZSI = Uout.at(iCell_Uin, State::IWR);

  // Local ionisation fraction
  real_t x = Uout.at(iCell_Uin, State::IXE);

  // Local reionisation time
  real_t zreold = Uout.at(iCell_Uin, State::IZR);

  // Derive temperature
  real_t e_tot = Uout.at(iCell_Uin, State::Ie_tot);
  real_t rho_u = Uout.at(iCell_Uin, State::Irho_vx);
  real_t rho_v = Uout.at(iCell_Uin, State::Irho_vy);
  real_t rho_w = Uout.at(iCell_Uin, State::Irho_vz);

  real_t pstar = rhostar * vstar * vstar;
  real_t e_cin = 0.5 * (rho_u*rho_u + rho_v*rho_v + rho_w*rho_w)/rho;
  real_t pressure = (e_tot - e_cin)*(gamma0-1.0);
  real_t pressure_SI = pressure*pstar/(aexp*aexp*aexp*aexp*aexp);

  real_t temp_SI = Uout.at(iCell_Uin, State::ITemp);
  // In case of dynamic mode, we need to recompute the temperature related to the e_tot and rho
  if(dynamic)
    temp_SI = pressure_SI /( (gamma0 - 1.0) * 1.5 * nHSI*(1+x) * Units::KBOLTZ);

  real_t temp_new_SI = temp_SI;
  real_t e_tot_new = e_tot;

  // Source of photons
  real_t deltaN = 0.0;
  real_t x1 = 0.0, y1 = 0.0, z1 = 0.0;  // Position of the source
  real_t r1 = (xpos-x1)*(xpos-x1)+(ypos-y1)*(ypos-y1)+(zpos-z1)*(zpos-z1);
  
  // Increase the photons number density due to sources when criterion is met
  if ( (mode==REGULAR && rho>rho_crit) || (mode==STROMGREN && r1<size*size && (xpos-x1)>0 && (ypos-y1)>0 && (zpos-z1)>0) ){ 
    deltaN = dtSI*(Ndot/(dxSI*dxSI*dxSI)); 
    NSI = NSI+deltaN;
  }

  // Absorption polynomial coefficients
  real_t nh_square_dt = nHSI*nHSI*dtSI;
  real_t alphab = get_alpha_b(temp_SI);
  real_t alpha = get_alpha_a(temp_SI);
  real_t beta = get_beta(temp_SI);
  
  real_t m = (alphab + beta)*nh_square_dt;
  real_t n = nHSI - (alpha + beta)*nHSI/sigma_n_c - alphab*nh_square_dt - 2.0*beta*nh_square_dt;
  real_t p = -nHSI*(1+x) - NSI - 1./(sigma_n_c*dtSI) + beta*nHSI/sigma_n_c + beta*nh_square_dt;
  real_t q = NSI + nHSI*x + x/(sigma_n_c*dtSI);

  // Update ionisation fraction
  real_t xnew = solve_raphson_newton(x, m, n, q, p);
  // xnew= x - (m*x*x*x +n*x*x +p*x +q)/(3*m*x*x +2*n*x +p);

  // Update NSI (equation 5 from  Aubert & Teyssier 2008)
  real_t NSI_new = NSI + beta*nHSI*nHSI*(1.-xnew)*xnew*dtSI - alphab*nHSI*nHSI*xnew*xnew*dtSI - nHSI*(xnew-x);
  NSI_new = (NSI_new/nstar)*(aexp*aexp*aexp); // switch back to code units

  // Update fluxes
  real_t fact = 1.0 + sigma_n_c*nHSI*dtSI*(1-xnew); //fact is dimensionless
  FXSI = FXSI/fact;
  FYSI = FYSI/fact;
  FZSI = FZSI/fact;

  real_t F = sqrt(FXSI*FXSI + FYSI*FYSI + FZSI*FZSI);
  real_t Fred = F/(ctilde*NSI_new);

  if(Fred > 1.0){
    FXSI=FXSI/F*ctilde*NSI_new;
    FYSI=FYSI/F*ctilde*NSI_new;
    FZSI=FZSI/F*ctilde*NSI_new;
  }

  if(apply_cooling){
    // Compute cooling and heating effects and derive new temperature
    const real_t c_rate = cooling_rate_density(temp_SI, nHSI, xnew);
    const real_t h_rate = heating_rate(nHSI, xnew, NSI, sigma_n_c, sigma_e_c, typical_energy);  // here we use the non-updated NSI value
    const real_t coef = 2. * (h_rate - c_rate) * dtSI / (3.0 * nHSI * (1.0 + xnew) * Units::KBOLTZ);
    temp_new_SI = FMAX((coef + temp_SI) / (1.0 + xnew - x), 10.0);

    // Update e_tot value
    real_t pressure_new_SI = (gamma0 - 1.0) * 1.5 * nHSI*(1+xnew) * Units::KBOLTZ * temp_new_SI;
    real_t pressure_new = pressure_new_SI / pstar * (aexp*aexp*aexp*aexp*aexp);
    e_tot_new = e_cin + pressure_new/(gamma0-1.0);
  }

  // Update zreion
  real_t zrenew = zreold;
  if( xnew>0.5 && abs(zreold)<=1e-6 ){
      zrenew = 1.0/aexp-1.0;
  }

  // Special case for Iliev 3 test where we overwrite the flux
  if(mode==SHADOW && xpos<=1.0/box_size){
      FXSI = 1e10/(nstar*vstar);
      FYSI = 0.0;
      FZSI = 0.0;
  }

  // Store results
  Uout.at(iCell_Uin, State::IDR) = NSI_new; // there should be a NSMIN like PMIN
  Uout.at(iCell_Uin, State::IUR) = FXSI;
  Uout.at(iCell_Uin, State::IVR) = FYSI;
  Uout.at(iCell_Uin, State::IWR) = FZSI;
  Uout.at(iCell_Uin, State::IXE) = xnew;
  Uout.at(iCell_Uin, State::IZR) = zrenew;
  Uout.at(iCell_Uin, State::ITemp) = temp_new_SI;

 if(dynamic)
    Uout.at( iCell_Uin, State::Ie_tot) = e_tot_new;
}


}// namespace
}// namespace dyablo

#include "hydro/CopyGhostBlockCellData.h"

namespace dyablo {

/**
 * @brief Ionization update algorithm
 * 
 * @tparam State the type of state to treat
 */
template<typename State_>
class IonizationUpdate_M1 : public IonizationUpdate {

private:
  ForeachCell& foreach_cell;
  Timers& timers;  
  RiemannParams params;
  BoundaryConditions bc_manager;

  real_t gamma0, rho_crit, ndot, temp_black_body;
  RadType mode;
  bool apply_cooling;
  bool dynamic;

public:
  using State     = State_;
  using PrimState = typename State::PrimState;
  using ConsState = typename State::ConsState;

  IonizationUpdate_M1(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  : foreach_cell(foreach_cell),
    timers(timers),
    params(configMap),
    bc_manager(configMap),
    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.666)),
    rho_crit(configMap.getValue<real_t>("ionization", "rho_crit", 0.3)),
    ndot(configMap.getValue<real_t>("ionization", "ndot", 1e56)),
    temp_black_body(configMap.getValue<real_t>("ionization", "temp_black_body", 50000)),
    mode(configMap.getValue<RadType>("ionization", "mode", REGULAR)),
    apply_cooling(configMap.getValue<bool>("ionization", "apply_cooling", true)),
    dynamic(configMap.getValue<bool>("ionization", "dynamic", false))
  {
  }

  ~IonizationUpdate_M1() {}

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

  template< int ndim >
  void update_aux( UserData& U, ScalarSimulationData& scalar_data) 
  {
    
    real_t dt = scalar_data.get<real_t>("dt");
    real_t aexp = scalar_data.get<real_t>("aexp");
    real_t tstar = scalar_data.get<real_t>("tstar");
    real_t vstar = scalar_data.get<real_t>("vstar");
    real_t rhostar = scalar_data.get<real_t>("rhostar");
    real_t dx = scalar_data.get<real_t>("dx");
    real_t clight_fraction = scalar_data.get<real_t>("clight_fraction");
    real_t ctilde = scalar_data.get<real_t>("ctilde");  // we use the ctilde at each time step
    real_t sigma_n_c = scalar_data.get<real_t>("sigma_n_c");  
    real_t sigma_e_c = scalar_data.get<real_t>("sigma_e_c");  
    real_t typical_energy = scalar_data.get<real_t>("typical_energy");
    real_t box_size = vstar*tstar/dx;

    const RadType mode = this->mode;
    bool apply_cooling = this->apply_cooling;
    bool dynamic = this->dynamic;

    real_t gamma0 = this->gamma0;
    real_t rho_crit = this->rho_crit;
    real_t ndot = this->ndot;
    auto bc_manager = this->bc_manager;
    const RiemannParams& params = this->params; 

    timers.get("IonizationUpdate_M1").start();

    auto fields_info = ConsState::getFieldsInfo();
    UserData::FieldAccessor Uin = U.getAccessor( fields_info );
    auto fields_info_next = fields_info;
    for( auto& p : fields_info_next )
      p.name += "_next";
    UserData::FieldAccessor Uout = U.getAccessor( fields_info_next );

    ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

    ForeachCell& foreach_cell = this->foreach_cell;
    auto fm_prim = PrimState::getFieldManager().get_id2index();
    auto fm_cons = ConsState::getFieldManager().get_id2index();
    
    // Create abstract temporary ghosted arrays for patches 
    PatchArray::Ref Ugroup_ = foreach_cell.reserve_patch_tmp("Ugroup", 2, 2, (ndim == 3)?2:0, fm_cons, State::N);
    PatchArray::Ref Qgroup_ = foreach_cell.reserve_patch_tmp("Qgroup", 2, 2, (ndim == 3)?2:0, fm_prim, State::N);
    
    // Iterate over patches
    foreach_cell.foreach_patch( "IonizationUpdate_M1::update",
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
        auto cen = cellmetadata.getCellCenter(iCell_Uout);

        ConsState u0{};
        getConservativeState<ndim>(Uin,  iCell_Uout, u0);
        setConservativeState<ndim>(Uout, iCell_Uout, u0);   

        // ajouter code pour remplir ISRC

       if(mode==BUNNY)
          apply_rad_source_bunny<ndim, ConsRadState>(iCell_Uout, Uout, cen[IX], cen[IY], cen[IZ]);
        else
          apply_rad_chem<ndim, ConsRadState>(iCell_Uout, Uout, cen[IX], cen[IY], cen[IZ], gamma0, rho_crit, dt, dx, ctilde, aexp, tstar, box_size,
                                              rhostar, vstar, size[IX], ndot, mode, apply_cooling, dynamic, sigma_n_c, sigma_e_c, typical_energy);
      });
  });

    timers.get("IonizationUpdate_M1").stop();
  }


};

} // namespace dyablo

FACTORY_REGISTER( dyablo::IonizationUpdateFactory, 
                  dyablo::IonizationUpdate_M1<dyablo::RadState>, 
                  "IonizationUpdate_M1")
