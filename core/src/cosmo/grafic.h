#include <fstream>
#include <iostream>
#include <stdexcept>
#include "kokkos_shared.h"
#include "PhysicsConstants.h"
#include "Friedmann.h"

using namespace std;


// A Structure for the Grafic Header format
struct hdrparam{
  int32_t nx,ny,nz;
  float dx;
  float xo,yo,zo;
  float astart;
  float om,ov,H0;
};


// A Structure for Supercomoving Units
struct supercomoving{
    
  double rstar; 
  double rhostar;
  double tstar; 
  double vstar; 
  double pstar; 
};


// The Grafic IC class
class grafic{
  
 public:

  hdrparam hdr;   // the header
  float ob; // ugly fix for omegab not being present in the grafic header...
  supercomoving cosmounits;// supercomoving star units
  friedmann cosmotime;

  int32_t levelx,levely,levelz;
  
  // IC cubes
  Kokkos::View<float*> kdens;
  Kokkos::View<float*> kvelx;
  Kokkos::View<float*> kvely;
  Kokkos::View<float*> kvelz;

  void readHeader(std::string);
  void readFile(std::string, Kokkos::View<float*>&);
  void readdata(std::string);
  void compute_supercomoving();
  void setup_cosmotime();
  void printHeader();
  int getLevel(int);
};