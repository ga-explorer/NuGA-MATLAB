classdef Ladder
    %LADDER The ladder of operator classes: less symmetry means a larger class (static methods).
    %   t = nuga.symmetry.Ladder.overview()          struct array that describes all classes
    %   r = nuga.symmetry.Ladder.cyclicRungs(n)      computable classes on the phasor space R^(2n)
    %   r = nuga.symmetry.Ladder.dihedralRungs(n)    the same with phase-order reversal
    %   r = nuga.symmetry.Ladder.circuitRungs(n, c)  classes of c stacked n-phase circuits
    %   s = nuga.symmetry.Ladder.classify(A, rungs)  distance of A from each class
    %
    %   A rung is a struct with the fields Name, Group and ClassDimension.
    %
    %   Example
    %     s = nuga.symmetry.Ladder.classify(eye(6) + 0.1 * randn(6));
    %     for k = 1:numel(s), fprintf('%-30s %.3f\n', s(k).Name, s(k).Rho); end
    %
    %   See also nuga.symmetry.Groups, nuga.symmetry.Operators.

    methods (Static)
        function t = overview()
            %OVERVIEW Struct array with the fields Symmetry, OperatorClass, Transform, TransferObject and Source.
            rows = {
                'SO(N), N ≥ 3, with time shifts', 'Scalar filters', 'Fourier transform', 'One real-coefficient filter', 'Dalal; Cor. 1.1'
                'SO(2)ᴹ (TOPs torus) + shifts', 'Per-plane complex filters', 'Per-plane FT', 'M complex responses', 'Dalal TOPs; Cor. 1.2'
                'SU(2) on dual-polarization ℝ⁴ + shifts', 'Quaternion filters; time-invariant part complex scalar', 'FT per polarization pair', 'One quaternion per frequency', 'Thm 13'
                'Dₙ × U(1)_J (one frequency)', 'Balanced reciprocal circuits', 'Generalized Clarke Cₙ', '⌊n/2⌋+1 complex gains, λₖ = λₙ₋ₖ', 'Thm 12'
                'Dₙ × U(1)_J on c circuits', 'Coupled reciprocal circuits', 'Cₙ per circuit', 'c × c complex matrix per piece', 'Thm 12, Prop. 12.1'
                'ℤₙ × U(1)_J (one frequency)', 'Balanced circuits', 'DFT over phases (Thm 8 sparse form)', 'n complex sequence gains', 'Cor. 1.3'
                'ℤₙ only (one frequency)', 'Balanced, widely linear', 'Modal projectors + J-split', 'Complex gains + conjugate k → −k blocks', 'Montoya–Eid; Cor. 1.3, Thm 2'
                'ℤₙ × ℤ_T (periodic)', 'Balanced LTI periodic systems', '2-D DFT', 'Surface H(k, m)', 'Thm 3; Thm 4'
                'ℤₙ × twisted shifts at ω₀', 'Balanced rotating-frame systems', '2-D DFT + mirror pairing', '2 × 2 widely linear blocks on (ω, 2ω₀ − ω)', 'Thm 5; passivity Thm 20'
                'ℤ_T₀ (period-T₀ shifts only)', 'LPTV systems', 'Harmonic transfer function', 'Matrix of sidebands', 'literature'
                'None (time shifts only)', 'All LTI multichannel systems', 'FT + polarization split', 'Full matrix Ĥ(ω)', 'Thm 3; Thm 6'
                'off the ladder', 'Steered (rotor) convolutions: nonlinear', 'none', 'Linear part h₁ (Haar projection) + nonlinear part', 'Thms 16–18'
                };
            t = cell2struct(rows, {'Symmetry', 'OperatorClass', 'Transform', 'TransferObject', 'Source'}, 2).';
        end

        function r = cyclicRungs(n)
            %CYCLICRUNGS One real gain per sequence (n), balanced circuits (2n), balanced widely linear (4n), complex-linear (2n^2).
            rung = @nuga.symmetry.Ladder.rung;
            r = [rung('one real gain per sequence', nuga.symmetry.Groups.cyclicPhaseShiftWithQuarterTurnAndConjugation(n), n), ...
                rung('balanced circuits', nuga.symmetry.Groups.cyclicPhaseShiftWithQuarterTurn(n), 2 * n), ...
                rung('balanced widely linear', nuga.symmetry.Groups.cyclicPhaseShift(n), 4 * n), ...
                rung('complex-linear', nuga.symmetry.Groups.quarterTurn(n), 2 * n ^ 2)];
        end

        function r = dihedralRungs(n)
            %DIHEDRALRUNGS The classes of balanced reciprocal circuits.
            rung = @nuga.symmetry.Ladder.rung;
            pieces = floor(n / 2) + 1;
            r = [rung('balanced reciprocal circuits', nuga.symmetry.Dihedral.phaseShiftWithQuarterTurn(n), 2 * pieces), ...
                rung('balanced reciprocal widely linear', nuga.symmetry.Dihedral.phaseShift(n), 4 * pieces)];
        end

        function r = circuitRungs(n, circuits)
            %CIRCUITRUNGS The classes of c stacked n-phase circuits; dimensions 8, 16, 24 for n = 3, c = 2.
            rung = @nuga.symmetry.Ladder.rung;
            pieces = floor(n / 2) + 1;
            D = @nuga.symmetry.Dihedral.onCircuits;
            r = [rung('transposed circuits (coupled reciprocal)', D(n, circuits), 2 * circuits ^ 2 * pieces), ...
                rung('untransposed balanced circuits', D(n, circuits, false), 2 * circuits ^ 2 * n)];
            if circuits == 2
                r = [rung('identical transposed circuits (sum/difference modes)', D(n, 2, true, true), 4 * pieces), r];
            end
        end

        function s = classify(A, rungs)
            %CLASSIFY The rungs with one more field Rho, the relative distance of the 2n x 2n matrix A from the class.
            n = size(A, 1) / 2;
            if n ~= fix(n)
                error('nuga:ValueError', 'A phasor operator acts on R^(2n).');
            end
            if nargin < 2, rungs = nuga.symmetry.Ladder.cyclicRungs(n); end
            s = rungs;
            for k = 1:numel(s)
                s(k).Rho = nuga.symmetry.Operators.rho(A, s(k).Group);
            end
        end
    end

    methods (Static, Hidden)
        function r = rung(name, group, classDimension)
            %RUNG Struct of one class.
            r = struct('Name', name, 'Group', group, 'ClassDimension', classDimension);
        end
    end
end
