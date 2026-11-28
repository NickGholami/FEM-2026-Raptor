program pointstress

   !! Validation tool (not part of the course program).
   !! Runs the normal solver (input, initial, displ) and afterwards writes the
   !! stress at a 5 x 5 grid of points (xi, eta) in every element to <input>_pts.csv,
   !! using plane42_ss_point, so the Q6/QM6 bump strains are included (step 3/4).

   use types
   use fedata
   use processor
   use fea
   use plane42
   implicit none

   integer :: e, i, a, b
   real(wp) :: xe(8), de(8), s(3), n(2,8), bmat(3,8), jac(2,2), detjac, xp, yp
   real(wp), parameter :: q(5) = [-1.0_wp, -0.5_wp, 0.0_wp, 0.5_wp, 1.0_wp]
   character(len=50) :: fn

   call input
   call initial
   call displ

   open (10, file = '.fem_filename'); read (10, '(a50)') fn; close (10)
   open (20, file = trim(fn)//'_pts.csv')
   write (20, '(a)') 'e,xi,eta,x,y,sx,sy,txy'
   do e = 1, ne
      if (element(e)%id /= 2) cycle
      do i = 1, 4
         xe(2*i-1) = x(element(e)%ix(i), 1)
         xe(2*i)   = x(element(e)%ix(i), 2)
         de(2*i-1) = d(2*element(e)%ix(i) - 1)
         de(2*i)   = d(2*element(e)%ix(i))
      end do
      do a = 1, 5
         do b = 1, 5
            call shape(xe, q(a), q(b), n, bmat, jac, detjac)
            xp = sum(n(1,1:8:2) * xe(1:8:2))
            yp = sum(n(1,1:8:2) * xe(2:8:2))
            call plane42_ss_point(xe, de, mprop(element(e)%mat)%young, mprop(element(e)%mat)%nu, q(a), q(b), s)
            write (20, '(i0,7(",",es22.14))') e, q(a), q(b), xp, yp, s
         end do
      end do
   end do
   close (20)
end program pointstress
