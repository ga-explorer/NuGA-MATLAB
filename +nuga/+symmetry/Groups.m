classdef Groups
    %GROUPS Named symmetry groups of polyphase signals, and the matrices they are made of (static methods).
    %   Channel symmetries
    %     cyclicChannelShift(n)       Z_n on R^n; its commutant is the real circulants
    %     cyclicPhaseShift(n)         Z_n on the phasor space R^(2n); class dimension 4n
    %     quarterTurn(n)              U(1)_J on R^(2n): the complex-linear maps, dimension 2n^2
    %     phasorConjugation(n)        the conjugation of phasors
    %     cyclicPhaseShiftWithQuarterTurn(n)                 balanced circuits, dimension 2n
    %     cyclicPhaseShiftWithQuarterTurnAndConjugation(n)   real circulants, dimension n
    %     specialOrthogonal(n), topsTorus(planes)
    %     phasePermutations(n)        all permutations of n phases
    %     dualThreePhase(reciprocal)  two three-phase windings whose axes are 30 degrees apart
    %   Time symmetries of signals with period T and N channels
    %     timeShift(T, N), twistedTimeShift(T, baseBin)
    %     liftToSignals(channelGroup, T), channelAndTime(channelGroup, T)
    %   Matrices
    %     quarterTurnMatrix, conjugationMatrix, cyclicShiftMatrix, reversalMatrix,
    %     twistedShiftMatrix, plainShiftOnComplexSignal, toRealified, fromRealified
    %
    %   Example: how far is a matrix from a balanced circuit?
    %     g = nuga.symmetry.Groups.cyclicPhaseShiftWithQuarterTurn(3);
    %     nuga.symmetry.Operators.rho(randn(6), g)
    %
    %   See also nuga.symmetry.Dihedral, nuga.symmetry.DualPolarization, nuga.symmetry.SymmetryGroup.

    methods (Static)
        % ------------------------------------------------------------------- matrices

        function J = quarterTurnMatrix(n)
            %QUARTERTURNMATRIX J on R^(2n): multiplication by i, [Re z; Im z] -> [-Im z; Re z].
            J = [zeros(n), -eye(n); eye(n), zeros(n)];
        end

        function K = conjugationMatrix(n)
            %CONJUGATIONMATRIX [Re z; Im z] -> [Re z; -Im z]. It anticommutes with J.
            K = diag([ones(1, n), -ones(1, n)]);
        end

        function P = cyclicShiftMatrix(n)
            %CYCLICSHIFTMATRIX (P*u)(i) = u(i - 1): phase a -> b -> c -> ...
            P = circshift(eye(n), 1, 1);
        end

        function R = reversalMatrix(n)
            %REVERSALMATRIX Keeps phase a and reverses the phase order.
            I = eye(n);
            R = I([1, n:-1:2], :);
        end

        function T = twistedShiftMatrix(period, baseBin, s)
            %TWISTEDSHIFTMATRIX Complex matrix of z(t) -> exp(i*w0*s) * z(t - s), with w0 = 2*pi*baseBin/period.
            T = circshift(eye(period), s, 1) * nuga.symmetry.Kernels.unitRoots(period, baseBin * s);
        end

        function M = plainShiftOnComplexSignal(period, s)
            %PLAINSHIFTONCOMPLEXSIGNAL The time shift by s samples on [Re z; Im z].
            M = nuga.symmetry.Kernels.realify(nuga.symmetry.Groups.twistedShiftMatrix(period, 0, s));
        end

        function v = toRealified(z)
            %TOREALIFIED [real(z); imag(z)] for the columns of z.
            v = [real(z); imag(z)];
        end

        function z = fromRealified(v)
            %FROMREALIFIED The inverse of toRealified.
            n = size(v, 1) / 2;
            if n ~= fix(n)
                error('nuga:ValueError', 'A realified vector must have an even length.');
            end
            z = complex(v(1:n, :), v(n + 1:end, :));
        end

        % --------------------------------------------------------- channel symmetries

        function g = cyclicChannelShift(n)
            %CYCLICCHANNELSHIFT Z_n on R^n. Commutant: real circulants, dimension n.
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('ℤ%d on ℝ^%d', n, n), {nuga.symmetry.Groups.cyclicShiftMatrix(n)});
        end

        function g = cyclicPhaseShift(n)
            %CYCLICPHASESHIFT Z_n on the phasor space R^(2n), without J. Commutant dimension 4n.
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('ℤ%d on ℝ^%d', n, 2 * n), ...
                {kron(eye(2), nuga.symmetry.Groups.cyclicShiftMatrix(n))});
        end

        function g = quarterTurn(n)
            %QUARTERTURN U(1)_J on R^(2n). Commutant: all complex-linear maps, dimension 2n^2.
            g = nuga.symmetry.CircleGroup(sprintf('U(1)_J on ℝ^%d', 2 * n), nuga.symmetry.Groups.quarterTurnMatrix(n));
        end

        function g = phasorConjugation(n)
            %PHASORCONJUGATION The group of the conjugation matrix and the identity.
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('⟨K⟩ on ℝ^%d', 2 * n), {nuga.symmetry.Groups.conjugationMatrix(n)});
        end

        function g = cyclicPhaseShiftWithQuarterTurn(n)
            %CYCLICPHASESHIFTWITHQUARTERTURN Z_n x U(1)_J: balanced circuits, one complex gain per sequence (dimension 2n).
            g = nuga.symmetry.ProductGroup(nuga.symmetry.Groups.cyclicPhaseShift(n), nuga.symmetry.Groups.quarterTurn(n), ...
                sprintf('ℤ%d × U(1)_J on ℝ^%d', n, 2 * n));
        end

        function g = cyclicPhaseShiftWithQuarterTurnAndConjugation(n)
            %CYCLICPHASESHIFTWITHQUARTERTURNANDCONJUGATION Real circulants, with conjugate gains for the sequences k and n - k (dimension n).
            %   It is built as the finite group of P, J and K. The powers of J have the same
            %   commutant as U(1)_J, and hence the same average.
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('ℤ%d × U(1)_J × ⟨K⟩ on ℝ^%d', n, 2 * n), ...
                {kron(eye(2), nuga.symmetry.Groups.cyclicShiftMatrix(n)), nuga.symmetry.Groups.quarterTurnMatrix(n), ...
                nuga.symmetry.Groups.conjugationMatrix(n)});
        end

        function g = specialOrthogonal(n)
            %SPECIALORTHOGONAL SO(n) on R^n.
            g = nuga.symmetry.RotationGroup(n);
        end

        function g = topsTorus(planes)
            %TOPSTORUS The rotations in the given number of coordinate planes.
            g = nuga.symmetry.TorusGroup(planes);
        end

        function g = phasePermutations(n)
            %PHASEPERMUTATIONS All permutations of n phases: devices that treat every pair of phases in the same way.
            g = nuga.symmetry.PermutationGroup(n);
        end

        function g = dualThreePhase(reciprocal)
            %DUALTHREEPHASE Two three-phase windings a1 b1 c1, a2 b2 c2 whose axes are 30 degrees apart, on the six phase quantities.
            %   A turn by 30 degrees maps a1 to a2, and a2 to -c1, because the axis at 60 degrees is opposite to the one at 240 degrees.
            %   The group has 12 elements and three planes: one for the fundamental and the harmonics 12k +- 1, one for the harmonics
            %   12k +- 5, and one for the zero sequences and the harmonics 12k +- 3. If reciprocal is true, the group also has the
            %   reflection that keeps the axis of a1.
            if nargin < 1, reciprocal = false; end
            angles = [0; 120; 240; 30; 150; 270];
            turn = @(images) double(mod(angles - images.', 360) == 0) - double(mod(angles - images.', 360) == 180);
            generators = {turn(angles + 30)};
            name = 'dual three-phase windings';
            if reciprocal, generators{2} = turn(-angles); name = [name ' with reflection']; end
            g = nuga.symmetry.FiniteMatrixGroup(name, generators);
        end

        % ------------------------------------------------------------ time symmetries

        function g = timeShift(period, channels)
            %TIMESHIFT Plain time shifts of signals. The commutant is the set of periodic convolutions.
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('ℤ%d time shifts (N = %d)', period, channels), ...
                {kron(nuga.symmetry.Groups.cyclicShiftMatrix(period), eye(channels))});
        end

        function g = twistedTimeShift(period, baseBin)
            %TWISTEDTIMESHIFT Twisted shifts of a complex signal on R^(2T): time shifts seen in a rotating frame.
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('twisted shifts (ω₀ at bin %d) on ℂ^%d', baseBin, period), ...
                {nuga.symmetry.Kernels.realify(nuga.symmetry.Groups.twistedShiftMatrix(period, baseBin, 1))});
        end

        function g = liftToSignals(channelGroup, period)
            %LIFTTOSIGNALS The channel group acting on every sample of a signal of the given period.
            g = nuga.symmetry.LiftedChannelGroup(channelGroup, period);
        end

        function g = channelAndTime(channelGroup, period)
            %CHANNELANDTIME The channel group together with the time shifts.
            g = nuga.symmetry.ProductGroup(nuga.symmetry.Groups.liftToSignals(channelGroup, period), ...
                nuga.symmetry.Groups.timeShift(period, channelGroup.Dimension), sprintf('%s × ℤ%d', channelGroup.Name, period));
        end
    end
end
