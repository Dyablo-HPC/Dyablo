#include "ionization/IonizationUpdate_base.h"
#include "utils/units/Units.h"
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
  void apply_rad_source_bunny(  const CellIndex& iCell_Uin,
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
   void apply_rad_chem(   const CellIndex& iCell_Uin,
                          const FieldArray& Uout,
                          real_t xpos, real_t ypos, real_t zpos,
                          real_t rho_crit,
                          real_t dt, real_t dx, real_t ctilde, real_t aexp, real_t tstar, real_t rhostar, 
                          real_t vstar, real_t clight_fraction, real_t size, real_t Ndot, RadType mode)
{
  
  real_t dtSI= dt*tstar*(aexp*aexp); //timestep in s
  real_t dxSI = dx*aexp;//m
  real_t nstar = rhostar/Units::PROTON_MASS;// <= 10^9 added to prevent overflows

  //Photon Source
  //real_t Ndot = 5e48/8.0; // photons/s created by a source  //1e56
  //real_t NdotSI= 4.87e-13/(aexp*aexp*aexp); // photons/s/m3

   // LOCAL Gaz density
  real_t rho = Uout.at(iCell_Uin, State::Irho);
  real_t rhoSI = rho*rhostar/(aexp*aexp*aexp); // physical gas density in kg/m3   we expect rhoSI = 1e3*mass_proton 
  real_t nHSI = rhoSI/Units::PROTON_MASS; // physical atom number density in atoms/m3

  // LOCAL Photon number Density
  real_t Norg = Uout.at(iCell_Uin, State::IDR);

  real_t NSI = Norg*nstar/(aexp*aexp*aexp);

  // LOCAL Flux
  real_t FXSI = Uout.at(iCell_Uin, State::IUR); // In principle we need a full conversion to physical quantites but since F is not used it's not necessary
  real_t FYSI = Uout.at(iCell_Uin, State::IVR); // In principle we need a full conversion to physical quantites but since F is not used it's not necessary
  real_t FZSI = Uout.at(iCell_Uin, State::IWR); // In principle we need a full conversion to physical quantites but since F is not used it's not necessary

  // LOCAL IONISATION FRACTION
  real_t x = Uout.at(iCell_Uin, State::IXE);

  // LOCAL REIONISATION TIME
  real_t zreold = Uout.at(iCell_Uin, State::IZR);
  
  //=============================================================
  // Let's GOOO

  // source of photons
  real_t deltaN = 0.0;
  real_t x1 = 0.0, y1 = 0.0, z1 = 0.0;  // position of the source
  real_t r1 = (xpos-x1)*(xpos-x1)+(ypos-y1)*(ypos-y1)+(zpos-z1)*(zpos-z1);
 // printf("%f %f\n",  r1, xpos);
  
  if ( (mode==CHEM && rho>rho_crit) || (mode==STROM && r1<size*size && (xpos-x1)>0 && (ypos-y1)>0 && (zpos-z1)>0) ){ 
    deltaN = dtSI*(Ndot/(dxSI*dxSI*dxSI)); //increase in photons number density due to sources
    NSI = NSI+deltaN;
    //printf("oct=%d i=%d j=%d k=%d r1=%f x=%f y=%f z=%f deltaN=%e nsi=%e\n",  iCell_Uin.getOct(), iCell_Uin.i, iCell_Uin.j, iCell_Uin.k, r1, xpos, ypos, zpos, deltaN, NSI);
  }

  // Absorption
  
  // --> polynomial coefficients
  real_t m = (Units::ALPHAB)*nHSI*nHSI*dtSI;
  real_t n = nHSI-(Units::ALPHAB)*nHSI/(Units::SIGMAC*clight_fraction)-Units::ALPHAB*nHSI*nHSI*dtSI;
  real_t p = -nHSI*(1+x) - NSI- 1./(Units::SIGMAC*clight_fraction*dtSI);
  real_t q = NSI + nHSI*x+ x/(Units::SIGMAC*clight_fraction*dtSI);
  //printf("m=%f n=%f p=%f q=%f\n",  m, n, p, q);

  //we need a root finder...
  // Raphson newton seems the best
  // xnew= x - (m*x*x*x +n*x*x +p*x +q)/(3*m*x*x +2*n*x +p);

  int nmax = 500;
  real_t error = 1e3;
  real_t xnew;
  real_t xold = x;
  int i=0;
  while((error>1e-6)&&(i<nmax)){
    real_t a=(m*xold*xold*xold +n*xold*xold +p*xold +q);
    real_t b=(3*m*xold*xold +2*n*xold +p);
    xnew = xold- a/b;
    if(isnan(xnew)){
      xnew = xold;
      printf("nan\n");
    }
    error=abs((xnew-xold)/xold);
    xold =  xnew;
    i = i+1;
  }

  xnew = FMIN(1.0-1e-6,xnew);
  xnew = FMAX(1e-6,xnew);

  real_t fact = 1.0+Units::SIGMAC*clight_fraction*nHSI*dtSI*(1-xnew);
  
  FXSI=FXSI/fact;
  FYSI=FYSI/fact;
  FZSI=FZSI/fact;
  //NSI=NSI/fact;
  
   //if((r1<(size*size))&&(((xpos-x1)>0)&&((ypos-y1)>0)&&((zpos-z1)>0)))
//printf("%f %f %f %f %e %e\n", NSI/fact, NSI - Units::ALPHAB*nHSI*nHSI*xnew*xnew*dtSI - nHSI*(xnew-x), fact, Units::ALPHAB*nHSI*nHSI*xnew*xnew*dtSI + nHSI*(xnew-x), nHSI, Norg);

  // New formula for updating NSI (equation 5 from  Aubert & Teyssier 2008)
  NSI = NSI - Units::ALPHAB*nHSI*nHSI*xnew*xnew*dtSI - nHSI*(xnew-x);

  NSI=(NSI/nstar)*(aexp*aexp*aexp); // switch back to code units

  real_t F=sqrt(FXSI*FXSI+FYSI*FYSI+FZSI*FZSI);
  real_t Fred=F/(ctilde*NSI);

  if(Fred>1.0){
    FXSI=FXSI/Fred*ctilde*NSI;
    FYSI=FYSI/Fred*ctilde*NSI;
    FZSI=FZSI/Fred*ctilde*NSI;
  }

  //zreion update
  real_t zrenew=zreold;
  if((xnew>0.5)&&(abs(zreold)<=1e-6)){
      zrenew=1.0/aexp-1.0;
    }

  // Store results
  Uout.at(iCell_Uin, State::IDR)=NSI; // there should be a NSMIN like PMIN
  Uout.at(iCell_Uin, State::IUR)=FXSI;
  Uout.at(iCell_Uin, State::IVR)=FYSI;
  Uout.at(iCell_Uin, State::IWR)=FZSI;
  Uout.at(iCell_Uin, State::IXE)=xnew;
  Uout.at(iCell_Uin, State::IZR)=zrenew;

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

  real_t rho_crit, ndot;
  RadType mode;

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
    rho_crit(configMap.getValue<real_t>("ionization", "rho_crit", 0.3)),
    ndot(configMap.getValue<real_t>("ionization", "ndot", 1e56)),
    mode(configMap.getValue<RadType>("ionization", "mode", CHEM))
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
    real_t rhostar = scalar_data.get<real_t>("rhostar");
    real_t vstar = scalar_data.get<real_t>("vstar");
    real_t dx = scalar_data.get<real_t>("dx");
    real_t clight_fraction = scalar_data.get<real_t>("clight_fraction");
    real_t ctilde = scalar_data.get<real_t>("ctilde");  // we use the ctilde at each time step

    const RadType mode = this->mode;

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
          apply_rad_chem<ndim, ConsRadState>(iCell_Uout, Uout, cen[IX], cen[IY], cen[IZ], rho_crit, dt, dx, ctilde, aexp, tstar, 
                                              rhostar, vstar, clight_fraction, size[IX], ndot, mode);
      });
  });

    timers.get("IonizationUpdate_M1").stop();
  }


};

} // namespace dyablo

FACTORY_REGISTER( dyablo::IonizationUpdateFactory, 
                  dyablo::IonizationUpdate_M1<dyablo::RadState>, 
                  "IonizationUpdate_M1")
