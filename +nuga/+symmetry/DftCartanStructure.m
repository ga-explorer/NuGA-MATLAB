classdef DftCartanStructure
    %DFTCARTANSTRUCTURE The n-point unitary DFT as expm(i*K), without computing eigenvectors.
    %   c = nuga.symmetry.DftCartanStructure(n). K = (pi/4) * (I + R - 2*H) with the Hartley matrix H
    %   and the reversal matrix R. The projectors on the eigenspaces are (I +- H)(I +- R) / 4.
    %
    %     c.projector(e)                  spectral projector of the eigenvalue e = 1, -1, -1i or 1i
    %     c.multiplicity(e), c.Multiplicities      in the order 1, -1, -1i, 1i
    %     c.realEigenbasis(e)             real orthonormal eigenvectors as columns
    %     c.eigenblade(e)                 skew matrix of the bivector of the eigenspace
    %     c.fractionalPower(t, alternativeBranch)       fractional DFT: I at 0, the DFT at 1
    %     c.realFractionalPath(t, alternativeBranch)    its real form expm(t * c.Generator)
    %     c.Logarithm, c.AlternativeLogarithm, c.Generator
    %     c.SpinLiftPeriod, c.SpinLiftScalarPart, c.PredictedCommutantDimension
    %     DftCartanStructure.predictedMultiplicities(n), predictedSpinLiftPeriod(n)     (static)
    %
    %   See also nuga.symmetry.RealifiedDftRotor, nuga.symmetry.SpinLift.

    properties (Constant)
        EIGENVALUES = [1, -1, -1i, 1i]          % eigenvalues of the unitary DFT
    end

    properties (Constant, Hidden)
        ANGLES = [0, pi, -pi / 2, pi / 2]       % their rotation angles
    end

    properties (SetAccess = private)
        Size                    % n
        Dft                     % unitary DFT matrix
        Hartley                 % Hartley matrix H
        Reversal                % reversal matrix R
        Logarithm               % symmetric matrix K with expm(i*K) = Dft
        AlternativeLogarithm    % the same with the angle -pi for the eigenvalue -1
        Projectors              % n x n x 4 spectral projectors
    end

    properties (Dependent)
        Multiplicities                  % 1 x 4 multiplicities of the eigenvalues 1, -1, -1i, 1i
        Generator                       % skew matrix [0, -K; K, 0] of the real form of the DFT
        PredictedCommutantDimension     % dimension of the commutant of the real form
        SpinLiftPeriod                  % order of the spinor of the DFT: 8 if mod(n, 4) is 0 or 3, else 4
        SpinLiftScalarPart              % its scalar part, 0 because -1 is always an eigenvalue
    end

    methods
        function obj = DftCartanStructure(n)
            %DFTCARTANSTRUCTURE DftCartanStructure(n) with n >= 2.
            if n < 2
                error('nuga:ValueError', 'N >= 2 is required.');
            end
            obj.Size = n;
            obj.Dft = nuga.symmetry.Transforms.dftMatrix(n);
            H = real(obj.Dft) - imag(obj.Dft);
            R = nuga.symmetry.Groups.reversalMatrix(n);
            I = eye(n);
            obj.Hartley = H;
            obj.Reversal = R;
            obj.Logarithm = (pi / 4) * (I + R - 2.0 * H);
            obj.AlternativeLogarithm = (pi / 4) * (2.0 * H * R - I - R);
            obj.Projectors = 0.25 * cat(3, (I + H) * (I + R), (I - H) * (I + R), (I + H) * (I - R), (I - H) * (I - R));
        end

        function P = projector(obj, eigenvalue)
            %PROJECTOR Real symmetric projector on the eigenspace of 1, -1, -1i or 1i.
            P = obj.Projectors(:, :, obj.indexOf(eigenvalue));
        end

        function m = multiplicity(obj, eigenvalue)
            %MULTIPLICITY Multiplicity of one eigenvalue.
            m = obj.Multiplicities(obj.indexOf(eigenvalue));
        end

        function m = get.Multiplicities(obj)
            m = zeros(1, 4);
            for k = 1:4
                m(k) = round(trace(obj.Projectors(:, :, k)));
            end
        end

        function V = realEigenbasis(obj, eigenvalue)
            %REALEIGENBASIS Real orthonormal eigenvectors as columns.
            P = obj.projector(eigenvalue);
            [V, D] = eig(0.5 * (P + P.'));
            V = V(:, diag(D) > 0.5);
        end

        function B = eigenblade(obj, eigenvalue)
            %EIGENBLADE Skew matrix [0, -P; P, 0] of the projector P of an eigenvalue.
            B = nuga.symmetry.Kernels.realify(1i * obj.projector(eigenvalue));
        end

        function B = get.Generator(obj)
            B = nuga.symmetry.Kernels.realify(1i * obj.Logarithm);
        end

        function F = fractionalPower(obj, t, alternativeBranch)
            %FRACTIONALPOWER The fractional DFT, a one-parameter group with the value I at 0 and the DFT at 1.
            %   alternativeBranch = true uses the angle -pi in place of pi.
            if nargin < 3, alternativeBranch = false; end
            angles = obj.ANGLES;
            if alternativeBranch, angles(2) = -pi; end
            n = obj.Size;
            F = reshape(reshape(obj.Projectors, n * n, 4) * exp(1i * t * angles(:)), n, n);
        end

        function M = realFractionalPath(obj, t, alternativeBranch)
            %REALFRACTIONALPATH Real form of the fractional DFT.
            if nargin < 3, alternativeBranch = false; end
            M = nuga.symmetry.Kernels.realify(obj.fractionalPower(t, alternativeBranch));
        end

        function d = get.PredictedCommutantDimension(obj)
            m = obj.Multiplicities;
            d = 4 * m(1) ^ 2 + 4 * m(2) ^ 2 + 2 * (m(3) + m(4)) ^ 2;
        end

        function p = get.SpinLiftPeriod(obj)
            m = obj.Multiplicities;
            p = 4 + 4 * mod(m(3) + m(4), 2);
        end

        function s = get.SpinLiftScalarPart(obj)
            s = prod(cos(obj.ANGLES / 2) .^ obj.Multiplicities);
        end
    end

    methods (Static)
        function m = predictedMultiplicities(n)
            %PREDICTEDMULTIPLICITIES Multiplicities of 1, -1, -1i, 1i from the size alone.
            m = floor([n / 4 + 1, (n + 2) / 4, (n + 1) / 4, (n - 1) / 4]);
        end

        function p = predictedSpinLiftPeriod(n)
            %PREDICTEDSPINLIFTPERIOD 8 if mod(n, 4) is 0 or 3, else 4.
            p = 4 + 4 * any(mod(n, 4) == [0, 3]);
        end
    end

    methods (Hidden)
        function k = indexOf(obj, eigenvalue)
            %INDEXOF Position of an eigenvalue in EIGENVALUES.
            k = find(abs(obj.EIGENVALUES - eigenvalue) < 1e-9);
            if isempty(k)
                error('nuga:ValueError', 'The eigenvalue must be 1, -1, -1i or 1i.');
            end
        end
    end
end
