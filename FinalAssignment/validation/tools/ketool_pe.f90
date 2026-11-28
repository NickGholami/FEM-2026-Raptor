program ketool_pe
   !! Validation tool: like ketool, but plane strain. Used for the round-off test E6.
   use types
   use fedata
   use plane42
   implicit none
   real(wp) :: xe(8), ke(8,8), E, nu, t
   integer :: i
   read (*, *) elform
   read (*, *) E, nu, t
   read (*, *) xe
   pstrain = .true.
   call plane42_ke(xe, E, nu, t, ke)
   do i = 1, 8
      write (*, '(8es24.15)') ke(i, :)
   end do
end program
