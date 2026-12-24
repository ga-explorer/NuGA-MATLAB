classdef BalancedStability
    %BALANCEDSTABILITY Stability of a balanced (circulant) state matrix, by one scalar test per sequence.
    %   s = nuga.symmetry.BalancedStability(firstColumn)
    %     s.SequenceEigenvalues       eigenvalues of the sequences
    %     s.Margin                    minus their largest real part
    %     s.IsStable                  true if the margin is positive
    %     s.certifies(D)              true if norm(D) is below the margin; then the matrix stays
    %                                 stable with the perturbation D, balanced or not
    %     s.spectralAbscissa(D)       largest real part of the eigenvalues with the perturbation
    %
    %   See also nuga.symmetry.CirculantOperator, nuga.symmetry.Passivity.

    properties (SetAccess = private)
        Loop                    % the nuga.symmetry.CirculantOperator
        Margin                  % stability margin
    end

    properties (Dependent)
        SequenceEigenvalues     % n x 1 eigenvalues
        IsStable                % true if Margin > 0
    end

    methods
        function obj = BalancedStability(firstColumn)
            %BALANCEDSTABILITY BalancedStability(firstColumn).
            obj.Loop = nuga.symmetry.CirculantOperator(firstColumn);
            obj.Margin = -max(real(obj.Loop.Eigenvalues));
        end

        function e = get.SequenceEigenvalues(obj), e = obj.Loop.Eigenvalues; end
        function tf = get.IsStable(obj), tf = obj.Margin > 0; end

        function tf = certifies(obj, perturbation)
            %CERTIFIES True if the 2-norm of the perturbation is below the margin.
            tf = norm(perturbation) < obj.Margin;
        end

        function a = spectralAbscissa(obj, perturbation)
            %SPECTRALABSCISSA Largest real part of the eigenvalues of the perturbed matrix.
            a = max(real(eig(obj.Loop.Matrix + perturbation)));
        end
    end
end
