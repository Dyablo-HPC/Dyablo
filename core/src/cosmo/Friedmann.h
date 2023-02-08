#define MAXITER 16
#define MAXJ 5

class friedmann{

 public:
  void setup_friedmann(double a1, double a2, double om, double ov, int n);
  double ttilde2aexp(double ttilde);
  double aexp2ttilde(double aexp);
  double integ_da_dt_tilde(double a, double b, double om, double ov, double tol);
  double faexp_tilde(double a, double om, double ov);


 private:
  
  double amin;
  double amax;
  double omegam;
  double omegav;
  int ntab;

  double* tab_aexp;
  double* tab_ttilde;
  double* tab_t;

};

