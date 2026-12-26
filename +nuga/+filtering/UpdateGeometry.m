classdef UpdateGeometry
    %UPDATEGEOMETRY A linear measurement as vectors and a blade of a Euclidean space.
    %   u = nuga.filtering.UpdateGeometry(mean, covariance, z, H, noise)
    %
    %     dataVector estimate errorVectors logLikelihood
    %
    %   Each random number of the problem with variance 1 is an axis of Space: first those of the state, then those of the
    %   noise. A random variable with mean 0 is a vector, and the covariance of two variables is their inner product. The
    %   measured variables span MeasurementBlade. The best estimate of the state is the projection on this blade, the error of
    %   the estimate is the rejection, and the weight of the blade is the root of the determinant of the innovation covariance.
    %
    %   This view is for teaching and for checks. nuga.filtering.LinearKalmanFilter gives the same numbers.
    %
    %   Example
    %     u = nuga.filtering.UpdateGeometry([0; 0], eye(2), 1, [1 1], 0.5);
    %     g = u.estimate(); g.Mean
    %
    %   See also nuga.filtering.LinearKalmanFilter.

    properties (SetAccess = private)
        Mean
        Space
        StateVectors        % one column for each coordinate of the state
        MeasurementVectors  % one column for each measured number
        Innovation
        MeasurementBlade    % the outer product of the measurement vectors
    end

    methods
        function obj = UpdateGeometry(mean, covariance, z, H, noise)
            if nargin == 0, return; end
            P = nuga.filtering.Covariance.of(covariance, numel(mean));
            R = nuga.filtering.Covariance.of(noise, numel(z));
            if ~P.IsFinite, error('nuga:ValueError', 'A state with unknown directions has no finite vectors.'); end
            r = size(R.Root, 2);
            obj.Mean = mean(:);
            obj.Space = nuga.EuclideanQuadraticSpace.euclidean(size(P.Root, 2) + r);
            obj.StateVectors = [P.Root, zeros(numel(mean), r)].';
            obj.MeasurementVectors = [H * P.Root, R.Root].';
            obj.Innovation = z(:) - H * obj.Mean;
            obj.MeasurementBlade = obj.Space.subspace(obj.MeasurementVectors);
            if obj.MeasurementBlade.isZero()
                error('nuga:ValueError', 'The measurements depend on each other, so their outer product is zero.');
            end
        end

        function y = dataVector(obj)
            %DATAVECTOR The vector of the measurement blade whose inner products with the measurement vectors are the innovations.
            %   It has the most probable values of all random numbers, and its squared length is the normalised innovation
            %   squared.
            Q = obj.MeasurementBlade.BasisMatrix;
            y = Q * ((obj.MeasurementVectors.' * Q) \ obj.Innovation);
        end

        function g = estimate(obj)
            %ESTIMATE The updated estimate, a nuga.filtering.Gaussian.
            g = nuga.filtering.Gaussian(obj.Mean + obj.StateVectors.' * obj.dataVector(), nuga.filtering.Covariance(obj.errorVectors().'));
        end

        function E = errorVectors(obj)
            %ERRORVECTORS The rejections of the state vectors from the measurement blade (columns).
            %   Their inner products are the updated covariance.
            Q = obj.MeasurementBlade.BasisMatrix;
            E = obj.StateVectors - Q * (Q.' * obj.StateVectors);
        end

        function v = logLikelihood(obj)
            %LOGLIKELIHOOD The logarithm of the density of the measurement.
            v = -0.5 * (sum(obj.dataVector() .^ 2) + numel(obj.Innovation) * log(2 * pi)) - log(abs(obj.MeasurementBlade.Weight));
        end
    end
end
