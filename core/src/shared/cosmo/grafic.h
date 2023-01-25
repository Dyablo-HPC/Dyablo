#include <fstream>
#include <iostream>
#include <stdexcept>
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


/**
 * Reading of the grafic header
*/
void grafic::readHeader(std::string inputDir){
  int32_t tag;
  fstream gfile ;
  
  gfile.open(inputDir, ios::in|ios::binary);

  if (gfile.is_open()) {
    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));   
    gfile.close();
  }
    else{
        throw std::invalid_argument( "Error while opening directory " + inputDir);
  } 
}


/**
 *  Compute supercomoving star units
*/
void grafic::compute_supercomoving(){

  // Some conversion factors to implement the supercomoving variables
  double cosmo_H0 = hdr.H0 * 1e3 / (1e6*PARSEC); // Hubble constant (s-1)
  double cosmo_rhoc = 3.* cosmo_H0 * cosmo_H0 / (8.*M_PI * NEWTON_G); // comoving critical density (kg/m3)
  double cosmo_om=hdr.om;
  //float cosmo_aexp=hdr.astart;

  // supercomoving units
  cosmounits.rstar = hdr.nx * hdr.dx * (1e6 * PARSEC); // box size in m                               
  cosmounits.rhostar = cosmo_rhoc * cosmo_om;
  cosmounits.tstar = 2. / cosmo_H0 / sqrt(cosmo_om); // sec
  cosmounits.vstar = cosmounits.rstar / cosmounits.tstar; //m/s
  cosmounits.pstar = cosmounits.rhostar * cosmounits.vstar * cosmounits.vstar;
}


/**
 * Reading grafic file
*/
void grafic::readFile(std::string inputDir, Kokkos::View<float*>& kview){

  int32_t tag;
  fstream gfile;
  int i;
  float *offset=0;
  float* data;

  gfile.open(inputDir, ios::in|ios::binary);
  if (gfile.is_open()) {
    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));

    int size = hdr.nx*hdr.ny*hdr.nz;
    
    data=(float*)calloc(size, sizeof(float));

    offset=data;
    for(i=0;i<hdr.nz;i++){
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)(offset),sizeof(float)*hdr.nx*hdr.ny);
      gfile.read((char*)&tag,sizeof(tag));
      offset+=hdr.nx*hdr.ny;
    }   
    gfile.close();

  auto mirror = create_mirror_view(kview);
  for(int i=0; i<size; i++){
    mirror(i) = data[i];
  }
    // Copy (dest, source)
  deep_copy(kview, mirror);

  }
  else{
        throw std::invalid_argument( "Error while opening directory " + inputDir);
  }
}


/**
 * Reading grafic files and filling data structures
 */
void grafic::readdata(std::string inputDir){

  // Initialize kokkos views
  readHeader(inputDir+ "/ic_deltab");
  int size = hdr.nx*hdr.ny*hdr.nz;
  kdens =  Kokkos::View<float*>("kdens", size);
  kvelx =  Kokkos::View<float*>("kvelx", size);
  kvely =  Kokkos::View<float*>("kvely", size);
  kvelz =  Kokkos::View<float*>("kvelz", size);

  // Read density and velocity files
  readFile(inputDir + "/ic_deltab", kdens);
  readFile(inputDir + "/ic_velbx", kvelx);
  readFile(inputDir + "/ic_velby", kvely);
  readFile(inputDir + "/ic_velbz", kvelz);

  levelx = getLevel(hdr.nx);
  levely = getLevel(hdr.ny);  
  levelz = getLevel(hdr.nz);  
}


/**
 * Setup cosmo times
*/
void grafic::setup_cosmotime(){
  cosmotime.setup_friedmann(hdr.astart*0.95,1.05,hdr.om,hdr.ov,262144);
  cosmotime.compute_friedmann();
}

/**
 * Print header
*/
void grafic::printHeader(){

 std::cout << "GRAFIC : header " << std::endl 
           << "nx = " << hdr.nx << std::endl
           << "ny = " << hdr.ny << std::endl
           << "nz = " << hdr.nz << std::endl
           << "levelx = " << levelx << std::endl
           << "levely = " << levely << std::endl
           << "levelz = " << levelz << std::endl
           << "x0 = " << hdr.xo << std::endl
           << "y0 = " << hdr.yo << std::endl
           << "z0 = " << hdr.zo << std::endl
           << "dx = " << hdr.dx << std::endl
           << "astart = " << hdr.astart << std::endl
           << "H0 = " << hdr.H0 << std::endl
           << "om = " << hdr.om << std::endl
           << "ov = " << hdr.ov << std::endl
           << "##########################" << std::endl;
}


/**
 * Get the power of a given number
*/
int grafic::getLevel(int n){
    
    int level = 0;

    if(n>0)
    {
        while(n%2 == 0)
        {
            n/=2;
            level++;
        }

}
    return level;
}
